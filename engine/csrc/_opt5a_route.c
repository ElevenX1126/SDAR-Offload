/*
 * Zero-dependency C fast path for SDAR Opt-5A expert routing:
 *   1) opt5a_greedy_swap: 0-ULP bit-exact match to PyTorch CPU greedy_swap
 *      on ARM64 (matches PyTorch NEON 4-lane float32 reduction order).
 *   2) opt5a_unique_i32: O(N) sorted unique for valid expert IDs (>= 0).
 *   3) opt5a_map_slots: fast LUT mapping from logical expert IDs to GPU slots.
 *
 * Compile with:
 *   gcc -O3 -fno-fast-math -ffp-contract=off -shared -fPIC -o _opt5a_route.so _opt5a_route.c
 */

#include <stdint.h>
#include <string.h>

#define MAX_E 256
#define MAX_T 16
#define MAX_K 16

/* Exact PyTorch ARM64 NEON 4-lane float32 sum order:
 * accumulates into 4 lanes v[0..3], then folds (((v0 + v1) + v2) + v3). */
static inline float sum_neon4(const float *a, int n) {
    if (n <= 0) return 0.0f;
    if (n <= 4) {
        float acc = a[0];
        for (int i = 1; i < n; ++i) acc += a[i];
        return acc;
    }
    float v0 = a[0], v1 = a[1], v2 = a[2], v3 = a[3];
    int i = 4;
    for (; i + 3 < n; i += 4) {
        v0 += a[i];
        v1 += a[i + 1];
        v2 += a[i + 2];
        v3 += a[i + 3];
    }
    if (i < n) v0 += a[i++];
    if (i < n) v1 += a[i++];
    if (i < n) v2 += a[i++];
    return ((v0 + v1) + v2) + v3;
}

/* Insert (val, eid) into descending top-K buffer of current length *len (<= K).
 * Tie-break: higher val first; if equal, smaller eid first. */
static inline void topk_insert(float *vals, int32_t *eids, int *len, int K, float v, int32_t e) {
    int n = *len;
    if (n == K && (v < vals[K - 1] || (v == vals[K - 1] && e > eids[K - 1]))) {
        return;
    }
    int pos = n;
    if (n < K) {
        *len = n + 1;
    } else {
        pos = K - 1;
    }
    while (pos > 0 && (v > vals[pos - 1] || (v == vals[pos - 1] && e < eids[pos - 1]))) {
        vals[pos] = vals[pos - 1];
        eids[pos] = eids[pos - 1];
        pos--;
    }
    vals[pos] = v;
    eids[pos] = e;
}

/* Fast unique sorted valid (>= 0, < E) expert IDs. Returns count. */
int opt5a_unique_i32(const int32_t *ids, int n, int E, int32_t *out_distinct) {
    uint8_t seen[MAX_E];
    if (E <= MAX_E) {
        memset(seen, 0, (size_t)E);
        for (int i = 0; i < n; ++i) {
            int32_t e = ids[i];
            if ((uint32_t)e < (uint32_t)E) {
                seen[e] = 1;
            }
        }
        int cnt = 0;
        for (int e = 0; e < E; ++e) {
            if (seen[e]) out_distinct[cnt++] = e;
        }
        return cnt;
    }
    return -1;
}

/* Map logical expert ids[0..n-1] to GPU slots using (wave_experts, wave_slots).
 * Returns 1 if any output slot < 0 (masked), else 0. */
int opt5a_map_slots(
    const int32_t *ids,
    int n,
    int E,
    const int32_t *wave_experts,
    const int32_t *wave_slots,
    int n_wave,
    int32_t *out_slots
) {
    int32_t lut[MAX_E];
    if (E > MAX_E) return -1;
    for (int e = 0; e < E; ++e) lut[e] = -1;
    for (int i = 0; i < n_wave; ++i) {
        int32_t e = wave_experts[i];
        if ((uint32_t)e < (uint32_t)E) lut[e] = wave_slots[i];
    }
    int has_masked = 0;
    for (int i = 0; i < n; ++i) {
        int32_t e = ids[i];
        int32_t s = ((uint32_t)e < (uint32_t)E) ? lut[e] : -1;
        out_slots[i] = s;
        if (s < 0) has_masked = 1;
    }
    return has_masked;
}

/* Split logical expert ids[0..n-1] & weights[0..n-1] into hit wave and miss wave
 * in a single CPU pass, writing ready-to-run tensors (eliminating 6 GPU masked_fill kernels
 * and 1 GPU (miss_ids < 0) kernel).
 *
 * - Entries belonging to hit_experts get hit_ids=slot, hit_w=w, miss_ids=outside, miss_w=0, keep_hit=1
 * - Entries belonging to miss_experts get hit_ids=outside, hit_w=0, miss_ids=slot, miss_w=w, keep_hit=0
 * - Invalid/padding entries (< 0) get outside, 0, outside, 0, keep_hit=1
 */
void opt5a_map_hit_miss(
    const int32_t *ids,
    const float *weights,
    int n,
    int E,
    const int32_t *wave_experts,
    const int32_t *wave_slots,
    int n_wave,
    const int32_t *miss_experts,
    int n_miss,
    int32_t outside,
    int32_t *out_hit_ids,
    float *out_hit_w,
    int32_t *out_miss_ids,
    float *out_miss_w,
    uint8_t *out_keep_hit
) {
    int32_t lut[MAX_E];
    uint8_t is_miss[MAX_E];
    if (E > MAX_E) return;
    for (int e = 0; e < E; ++e) {
        lut[e] = -1;
        is_miss[e] = 0;
    }
    for (int i = 0; i < n_wave; ++i) {
        int32_t e = wave_experts[i];
        if ((uint32_t)e < (uint32_t)E) lut[e] = wave_slots[i];
    }
    for (int i = 0; i < n_miss; ++i) {
        int32_t e = miss_experts[i];
        if ((uint32_t)e < (uint32_t)E) is_miss[e] = 1;
    }
    for (int i = 0; i < n; ++i) {
        int32_t e = ids[i];
        int32_t s = ((uint32_t)e < (uint32_t)E) ? lut[e] : -1;
        if (s < 0) {
            out_hit_ids[i] = outside;
            out_hit_w[i] = 0.0f;
            out_miss_ids[i] = outside;
            out_miss_w[i] = 0.0f;
            out_keep_hit[i] = 1;
        } else if (is_miss[e]) {
            out_hit_ids[i] = outside;
            out_hit_w[i] = 0.0f;
            out_miss_ids[i] = s;
            out_miss_w[i] = weights[i];
            out_keep_hit[i] = 0;
        } else {
            out_hit_ids[i] = s;
            out_hit_w[i] = weights[i];
            out_miss_ids[i] = outside;
            out_miss_w[i] = 0.0f;
            out_keep_hit[i] = 1;
        }
    }
}

/*
 * 0-ULP bit-exact C implementation of executor.greedy_swap.
 *
 * Returns n_distinct (>= 0) on success, or < 0 if dimensions exceed static limits.
 * Also writes out_meta:
 *   out_meta[0] = n_cands
 *   out_meta[1] = n_chosen
 *   out_native_sum[0] = native_sum (double)
 */
int opt5a_greedy_swap(
    const float *sc,               /* [T, E] row-major float32 softmax scores */
    const int32_t *topk_ids,       /* [T, K] int32 */
    const float *orig_weights,     /* [T, K] float32 (only read when exact_commit != 0) */
    int T,
    int E,
    int K,
    int block_size,
    const int32_t *resident_arr,
    int n_resident,
    int is_lam,                    /* 1 for mode=="lam", 0 for mode=="cap" */
    double eff_lam,
    int limit,
    int exact_commit,
    float commit_weight,
    int32_t *out_new_ids,          /* [T, K] int32 */
    float *out_new_weights,        /* [T, K] float32 */
    int32_t *out_distinct,         /* [<= E] sorted unique >= 0 */
    int32_t *out_chosen,           /* [<= E] chosen expert ids (unsorted or sorted by caller) */
    int32_t *out_meta,             /* [4]: n_cands, n_chosen, pool_size, tie_row_mask */
    int32_t *out_pool,             /* [<= E] final sorted pool (only needed if tie_row_mask != 0) */
    double *out_native_sum         /* [1] */
) {
    if (T <= 0 || T > MAX_T || E <= 0 || E > MAX_E || K <= 0 || K > MAX_K) {
        return -1;
    }

    uint8_t in_pool[MAX_E];
    memset(in_pool, 0, (size_t)E);
    int pool_size = 0;
    for (int i = 0; i < n_resident; ++i) {
        int32_t e = resident_arr[i];
        if ((uint32_t)e < (uint32_t)E && !in_pool[e]) {
            in_pool[e] = 1;
            pool_size++;
        }
    }

    /* Deduplicate and sort Ns[t] per row */
    int32_t ns[MAX_T][MAX_K];
    int ns_len[MAX_T];
    for (int t = 0; t < T; ++t) {
        int len = 0;
        const int32_t *row = topk_ids + t * K;
        for (int j = 0; j < K; ++j) {
            int32_t e = row[j];
            if (e < 0 || e >= E) continue;
            /* Check duplicate and insertion-sort ascending */
            int dup = 0;
            for (int m = 0; m < len; ++m) {
                if (ns[t][m] == e) { dup = 1; break; }
            }
            if (dup) continue;
            int p = len++;
            while (p > 0 && ns[t][p - 1] > e) {
                ns[t][p] = ns[t][p - 1];
                p--;
            }
            ns[t][p] = e;
        }
        ns_len[t] = len;
    }

    int act_start = 0;
    if (exact_commit && is_lam && T == 2 * block_size) {
        for (int t = 0; t < block_size; ++t) {
            for (int m = 0; m < ns_len[t]; ++m) {
                int32_t e = ns[t][m];
                if (!in_pool[e]) {
                    in_pool[e] = 1;
                    pool_size++;
                }
            }
        }
        act_start = block_size;
    } else {
        exact_commit = 0;
    }
    int n_act = T - act_start;

    /* Compute native_sum matching Python:
     * float(sum(sc[t, sorted(Ns[t])].sum() for t in act_rows if Ns[t]))
     * Notice Python sum() starts with int 0, so first tensor is float32, then float32 + float32. */
    float native_sum_f32 = 0.0f;
    int has_any_ns = 0;
    uint8_t cand_mask[MAX_E];
    memset(cand_mask, 0, (size_t)E);
    for (int t = act_start; t < T; ++t) {
        int len = ns_len[t];
        if (len > 0) {
            float tmp[MAX_K];
            const float *sc_t = sc + t * E;
            for (int m = 0; m < len; ++m) {
                int32_t e = ns[t][m];
                tmp[m] = sc_t[e];
                if (!in_pool[e]) cand_mask[e] = 1;
            }
            float row_s = sum_neon4(tmp, len);
            native_sum_f32 = has_any_ns ? (native_sum_f32 + row_s) : row_s;
            has_any_ns = 1;
        }
    }
    double native_sum = (double)native_sum_f32;

    /* Build ascending candidate list */
    int32_t cands[MAX_E];
    int n_cands = 0;
    for (int e = 0; e < E; ++e) {
        if (cand_mask[e]) cands[n_cands++] = e;
    }

    int use_row_w = (!exact_commit && is_lam && T == 2 * block_size && commit_weight != 1.0f);
    double threshold = is_lam ? (eff_lam * native_sum) : 0.0;

    /* Initialize per-row top-K values over initial pool (all T rows so final top-K is free!). */
    float top_val[MAX_T][MAX_K];
    int32_t top_eid[MAX_T][MAX_K];
    int top_len[MAX_T];
    for (int t = 0; t < T; ++t) top_len[t] = 0;

    if (pool_size > 0) {
        for (int e = 0; e < E; ++e) {
            if (!in_pool[e]) continue;
            for (int t = 0; t < T; ++t) {
                topk_insert(top_val[t], top_eid[t], &top_len[t], K, sc[t * E + e], e);
            }
        }
    }

    /* Greedy selection loop */
    uint8_t cand_used[MAX_E];
    memset(cand_used, 0, (size_t)n_cands);
    int n_chosen = 0;

    for (int step = 0; step < limit; ++step) {
        if (pool_size == 0) break;
        float cut[MAX_T];
        for (int a = 0; a < n_act; ++a) {
            int t = act_start + a;
            cut[a] = (top_len[t] >= K) ? top_val[t][K - 1] : -1e9f;
        }

        int best_ci = -1;
        float best_g = -1.0f;
        int rem_cnt = 0;

        for (int ci = 0; ci < n_cands; ++ci) {
            if (cand_used[ci]) continue;
            rem_cnt++;
            int32_t e = cands[ci];
            float diffs[MAX_T];
            for (int a = 0; a < n_act; ++a) {
                int t = act_start + a;
                float d = sc[t * E + e] - cut[a];
                if (d < 0.0f) d = 0.0f;
                if (use_row_w && t < block_size) d = d * commit_weight;
                diffs[a] = d;
            }
            float g = sum_neon4(diffs, n_act);
            if (best_ci < 0 || g > best_g) {
                best_ci = ci;
                best_g = g;
            }
        }
        if (rem_cnt == 0) break;
        double best_g_d = (double)best_g;
        if (best_g_d <= 0.0 || best_g_d <= threshold) break;

        cand_used[best_ci] = 1;
        int32_t chosen_e = cands[best_ci];
        in_pool[chosen_e] = 1;
        pool_size++;
        out_chosen[n_chosen++] = chosen_e;

        /* Incrementally update top-K across all T rows */
        for (int t = 0; t < T; ++t) {
            topk_insert(top_val[t], top_eid[t], &top_len[t], K, sc[t * E + chosen_e], chosen_e);
        }
    }

    /* Emit final top-K ids, normalized weights, and detect exact ties per row */
    int kk = (pool_size < K) ? pool_size : K;
    int32_t tie_row_mask = 0;
    for (int t = 0; t < T; ++t) {
        int32_t *id_row = out_new_ids + t * K;
        float *wt_row = out_new_weights + t * K;
        if (exact_commit && t < block_size) {
            const int32_t *orig_id = topk_ids + t * K;
            const float *orig_w = orig_weights + t * K;
            for (int j = 0; j < K; ++j) {
                id_row[j] = orig_id[j];
                wt_row[j] = orig_w[j];
            }
            continue;
        }
        int row_tie = 0;
        for (int j = 0; j + 1 < kk; ++j) {
            if (top_val[t][j] == top_val[t][j + 1]) {
                row_tie = 1;
                break;
            }
        }
        if (!row_tie && kk > 0 && pool_size > kk) {
            float kth_val = top_val[t][kk - 1];
            const float *sc_t = sc + t * E;
            int eq_cnt = 0;
            for (int e = 0; e < E; ++e) {
                if (in_pool[e] && sc_t[e] == kth_val) {
                    eq_cnt++;
                    if (eq_cnt > 1) { row_tie = 1; break; }
                }
            }
        }
        if (row_tie) {
            tie_row_mask |= (1 << t);
        }
        float s = sum_neon4(top_val[t], kk);
        for (int j = 0; j < kk; ++j) {
            id_row[j] = top_eid[t][j];
            wt_row[j] = top_val[t][j] / s;
        }
        for (int j = kk; j < K; ++j) {
            id_row[j] = -1;
            wt_row[j] = 0.0f;
        }
    }

    if (tie_row_mask && out_pool) {
        int pi = 0;
        for (int e = 0; e < E; ++e) {
            if (in_pool[e]) out_pool[pi++] = e;
        }
    }

    /* Collect sorted unique valid (>= 0) expert IDs */
    int n_dist = opt5a_unique_i32(out_new_ids, T * K, E, out_distinct);

    if (out_meta) {
        out_meta[0] = n_cands;
        out_meta[1] = n_chosen;
        out_meta[2] = pool_size;
        out_meta[3] = tie_row_mask;
    }
    if (out_native_sum) {
        out_native_sum[0] = native_sum;
    }
    return n_dist;
}

// GB10 (SM121, 273 GB/s LPDDR5X) 32-Slot Zero-Redundancy Fused BF16 MoE Kernels
// Designed for decode widths T in {1, 4, 8}, E = 32 GPU resident slots, I = 768, K = 2048.
// Key properties:
//   - Eliminates moe_align_block_size padding and intermediate_cache1 global memory roundtrip
//   - Fuses Gate + Up + SiLU * Mul directly in registers
//   - Groups tokens by active resident slot [0..31]: each expert weight is read ONCE from DRAM
//   - Inactive slots (cnt == 0) exit on the very first instruction (critical for Hit-First miss_wave)
//   - Fixed grid over E=32 slots, zero dynamic allocation when workspace is pre-allocated => 100% CUDA Graph safe
//   - Deterministic FP32 accumulation (no atomicAdd)

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int MAX_SLOTS = 32;
constexpr int MAX_TOK = 8;

__device__ __forceinline__ uint4 load_u4_cs(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 load_u4_nc(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

template <bool USE_LDCS>
__device__ __forceinline__ uint4 load_w_u4(const uint4* ptr) {
    if constexpr (USE_LDCS) {
        return load_u4_cs(ptr);
    } else {
        return load_u4_nc(ptr);
    }
}

__device__ __forceinline__ float dot8_bf16_u4(uint4 a, uint4 b) {
    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
    float2 fa0 = __bfloat1622float2(pa[0]);
    float2 fb0 = __bfloat1622float2(pb[0]);
    float2 fa1 = __bfloat1622float2(pa[1]);
    float2 fb1 = __bfloat1622float2(pb[1]);
    float2 fa2 = __bfloat1622float2(pa[2]);
    float2 fb2 = __bfloat1622float2(pb[2]);
    float2 fa3 = __bfloat1622float2(pa[3]);
    float2 fb3 = __bfloat1622float2(pb[3]);

    float acc = fa0.x * fb0.x + fa0.y * fb0.y;
    acc = fmaf(fa1.x, fb1.x, acc);
    acc = fmaf(fa1.y, fb1.y, acc);
    acc = fmaf(fa2.x, fb2.x, acc);
    acc = fmaf(fa2.y, fb2.y, acc);
    acc = fmaf(fa3.x, fb3.x, acc);
    acc = fmaf(fa3.y, fb3.y, acc);
    return acc;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

// ============================================================================
// Step 0: Build slot -> list of routed (token_idx, k_idx) pairs in < 1.5 us
// Single warp (32 threads): each thread owns one resident slot s in [0, 32).
// ============================================================================
__global__ void build_slot_routing_kernel(
    const int32_t* __restrict__ slots,     // [T, topk], entries in [-1, E-1]
    int32_t* __restrict__ slot_cnt,        // [E]
    int32_t* __restrict__ slot_tok,        // [E, MAX_TOK]
    int32_t* __restrict__ slot_flat_idx,   // [E, MAX_TOK]  (t * topk + k)
    int T,
    int topk,
    int E) {
    const int s = threadIdx.x;
    if (s >= E) return;

    int cnt = 0;
    const int total = T * topk;
    for (int idx = 0; idx < total; ++idx) {
        if (slots[idx] == s) {
            if (cnt < MAX_TOK) {
                slot_tok[s * MAX_TOK + cnt] = idx / topk;
                slot_flat_idx[s * MAX_TOK + cnt] = idx;
                cnt++;
            }
        }
    }
    slot_cnt[s] = cnt;
}

// ============================================================================
// Step 1: Fused W13 (Gate + Up) + SiLU * Mul
// w13 layout: [E, 2*I, K], where [s, 0:I, :] is gate_proj and [s, I:2*I, :] is up_proj.
// Grid: (ceil(I / (WARPS_PER_CTA * ROWS_PER_WARP)), E)
// ============================================================================
template <int WARPS_PER_CTA, int ROWS_PER_WARP, bool USE_LDCS>
__global__ void moe_fused_w13_silu_kernel(
    const __nv_bfloat16* __restrict__ hidden_states,  // [T, K]
    const __nv_bfloat16* __restrict__ w13,            // [E, 2*I, K]
    const int32_t* __restrict__ slot_cnt,             // [E]
    const int32_t* __restrict__ slot_tok,             // [E, MAX_TOK]
    const int32_t* __restrict__ slot_flat_idx,        // [E, MAX_TOK]
    __nv_bfloat16* __restrict__ inter_out,            // [T * topk, I]
    int I,
    int K) {
    const int s = blockIdx.y;
    const int cnt = slot_cnt[s];
    if (cnt == 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int base_n = (blockIdx.x * WARPS_PER_CTA + warp_id) * ROWS_PER_WARP;
    if (base_n >= I) return;
    const int valid_rows = min(ROWS_PER_WARP, I - base_n);

    // Load routed token indices into shared memory once
    __shared__ int s_tok[MAX_TOK];
    __shared__ int s_flat[MAX_TOK];
    if (tid < cnt) {
        s_tok[tid] = slot_tok[s * MAX_TOK + tid];
        s_flat[tid] = slot_flat_idx[s * MAX_TOK + tid];
    }

    // K_CHUNK = 1024 bf16 = 128 uint4 = 2 KB per active token (max 16 KB for cnt=8)
    constexpr int K_CHUNK = 1024;
    constexpr int K_CHUNK_U4 = K_CHUNK / 8;
    __shared__ uint4 smem_x[MAX_TOK][K_CHUNK_U4];
    __syncthreads();

    float acc_g[ROWS_PER_WARP][MAX_TOK];
    float acc_u[ROWS_PER_WARP][MAX_TOK];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
#pragma unroll
        for (int c = 0; c < MAX_TOK; ++c) {
            acc_g[r][c] = 0.0f;
            acc_u[r][c] = 0.0f;
        }
    }

    const int K_u4 = K >> 3;
    const int total_threads = WARPS_PER_CTA * 32;
    const int64_t expert_stride = static_cast<int64_t>(2 * I) * K;
    const __nv_bfloat16* w_expert = w13 + static_cast<int64_t>(s) * expert_stride;

    for (int k_base = 0; k_base < K_u4; k_base += K_CHUNK_U4) {
        const int chunk_u4 = min(K_CHUNK_U4, K_u4 - k_base);
        const int total_load = cnt * chunk_u4;
        for (int idx = tid; idx < total_load; idx += total_threads) {
            int c = idx / chunk_u4;
            int off = idx - c * chunk_u4;
            int t = s_tok[c];
            const uint4* xp = reinterpret_cast<const uint4*>(
                hidden_states + static_cast<int64_t>(t) * K);
            smem_x[c][off] = xp[k_base + off];
        }
        __syncthreads();

        if (cnt == 1) {
            // Fast specialized path for T=1 (AR) or single-token experts (most common!)
            for (int r = 0; r < valid_rows; ++r) {
                const int n = base_n + r;
                const uint4* wg_ptr = reinterpret_cast<const uint4*>(
                    w_expert + static_cast<int64_t>(n) * K) + k_base;
                const uint4* wu_ptr = reinterpret_cast<const uint4*>(
                    w_expert + static_cast<int64_t>(I + n) * K) + k_base;
                for (int i = lane_id; i < chunk_u4; i += 32) {
                    const uint4 xv = smem_x[0][i];
                    const uint4 wgv = load_w_u4<USE_LDCS>(wg_ptr + i);
                    const uint4 wuv = load_w_u4<USE_LDCS>(wu_ptr + i);
                    acc_g[r][0] += dot8_bf16_u4(xv, wgv);
                    acc_u[r][0] += dot8_bf16_u4(xv, wuv);
                }
            }
        } else {
            // General multi-token path (SDAR T=4/8): read each weight row ONCE across all cnt tokens
            for (int r = 0; r < valid_rows; ++r) {
                const int n = base_n + r;
                const uint4* wg_ptr = reinterpret_cast<const uint4*>(
                    w_expert + static_cast<int64_t>(n) * K) + k_base;
                const uint4* wu_ptr = reinterpret_cast<const uint4*>(
                    w_expert + static_cast<int64_t>(I + n) * K) + k_base;
                for (int i = lane_id; i < chunk_u4; i += 32) {
                    const uint4 wgv = load_w_u4<USE_LDCS>(wg_ptr + i);
                    const uint4 wuv = load_w_u4<USE_LDCS>(wu_ptr + i);
                    for (int c = 0; c < cnt; ++c) {
                        const uint4 xv = smem_x[c][i];
                        acc_g[r][c] += dot8_bf16_u4(xv, wgv);
                        acc_u[r][c] += dot8_bf16_u4(xv, wuv);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Reduce + fused SiLU(gate) * up in FP32, store BF16 intermediate
    for (int r = 0; r < valid_rows; ++r) {
        const int n = base_n + r;
        for (int c = 0; c < cnt; ++c) {
            float g = warp_reduce_sum(acc_g[r][c]);
            float u = warp_reduce_sum(acc_u[r][c]);
            if (lane_id == 0) {
                float act = (g / (1.0f + expf(-g))) * u;
                inter_out[static_cast<int64_t>(s_flat[c]) * I + n] = __float2bfloat16(act);
            }
        }
    }
}

// ============================================================================
// Step 2: Fused W2 (Down) + Router Weight Scaling
// w2 layout: [E, K, I] where K = 2048, I = 768 (96 uint4s -> fits entirely in 12 KB smem!).
// Writes directly to out_entries[flat_idx, h] ONLY for active routed entries.
// In Hit-First split-wave mode, hit_wave and miss_wave write disjoint flat_idx entries
// into the SAME out_entries buffer, eliminating torch.where merge completely!
// ============================================================================
template <int WARPS_PER_CTA, int ROWS_PER_WARP, bool USE_LDCS>
__global__ void moe_fused_w2_kernel(
    const __nv_bfloat16* __restrict__ inter_in,       // [T * topk, I]
    const __nv_bfloat16* __restrict__ w2,             // [E, K, I]
    const float* __restrict__ topk_weights,           // [T * topk] (fp32)
    const int32_t* __restrict__ slot_cnt,             // [E]
    const int32_t* __restrict__ slot_flat_idx,        // [E, MAX_TOK]
    __nv_bfloat16* __restrict__ out_entries,          // [T * topk, K]
    int I,
    int K) {
    const int s = blockIdx.y;
    const int cnt = slot_cnt[s];
    if (cnt == 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int base_h = (blockIdx.x * WARPS_PER_CTA + warp_id) * ROWS_PER_WARP;
    if (base_h >= K) return;
    const int valid_rows = min(ROWS_PER_WARP, K - base_h);

    __shared__ int s_flat[MAX_TOK];
    __shared__ float s_weight[MAX_TOK];
    if (tid < cnt) {
        int fi = slot_flat_idx[s * MAX_TOK + tid];
        s_flat[tid] = fi;
        s_weight[tid] = topk_weights[fi];
    }

    // I = 768 -> 96 uint4s -> 1.5 KB per token -> 12 KB max for cnt=8 (supports up to I=1024)
    constexpr int MAX_I_U4 = 128;
    __shared__ uint4 smem_inter[MAX_TOK][MAX_I_U4];
    __syncthreads();

    const int I_u4 = I >> 3;
    const int total_threads = WARPS_PER_CTA * 32;
    const int total_load = cnt * I_u4;
    for (int idx = tid; idx < total_load; idx += total_threads) {
        int c = idx / I_u4;
        int off = idx - c * I_u4;
        const uint4* ip = reinterpret_cast<const uint4*>(
            inter_in + static_cast<int64_t>(s_flat[c]) * I);
        smem_inter[c][off] = ip[off];
    }
    __syncthreads();

    const int64_t expert_stride = static_cast<int64_t>(K) * I;
    const __nv_bfloat16* w_expert = w2 + static_cast<int64_t>(s) * expert_stride;

    float acc[ROWS_PER_WARP][MAX_TOK];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
#pragma unroll
        for (int c = 0; c < MAX_TOK; ++c) {
            acc[r][c] = 0.0f;
        }
    }

    if (cnt == 1) {
        for (int r = 0; r < valid_rows; ++r) {
            const int h = base_h + r;
            const uint4* wd_ptr = reinterpret_cast<const uint4*>(
                w_expert + static_cast<int64_t>(h) * I);
#pragma unroll
            for (int i = lane_id; i < I_u4; i += 32) {
                const uint4 wdv = load_w_u4<USE_LDCS>(wd_ptr + i);
                acc[r][0] += dot8_bf16_u4(smem_inter[0][i], wdv);
            }
        }
    } else {
        for (int r = 0; r < valid_rows; ++r) {
            const int h = base_h + r;
            const uint4* wd_ptr = reinterpret_cast<const uint4*>(
                w_expert + static_cast<int64_t>(h) * I);
            for (int i = lane_id; i < I_u4; i += 32) {
                const uint4 wdv = load_w_u4<USE_LDCS>(wd_ptr + i);
                for (int c = 0; c < cnt; ++c) {
                    acc[r][c] += dot8_bf16_u4(smem_inter[c][i], wdv);
                }
            }
        }
    }

    for (int r = 0; r < valid_rows; ++r) {
        const int h = base_h + r;
        for (int c = 0; c < cnt; ++c) {
            float sum = warp_reduce_sum(acc[r][c]);
            if (lane_id == 0) {
                out_entries[static_cast<int64_t>(s_flat[c]) * K + h] =
                    __float2bfloat16(sum * s_weight[c]);
            }
        }
    }
}

// ============================================================================
// Step 3: Fast Vectorized Top-K Sum Combine ([T, topk, K] -> [T, K])
// Grid = (T, ceil(K / (256 * 8))) -> processes 8 BF16 per thread in FP32, < 2 us.
// ============================================================================
__global__ void moe_combine_topk_bf16_kernel(
    const __nv_bfloat16* __restrict__ entries,  // [T, topk, K]
    __nv_bfloat16* __restrict__ out,            // [T, K]
    int topk,
    int K,
    float routed_scaling_factor) {
    const int t = blockIdx.x;
    const int vec_idx = blockIdx.y * blockDim.x + threadIdx.x;
    const int K_u4 = K >> 3;
    if (vec_idx >= K_u4) return;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int64_t tok_base = static_cast<int64_t>(t) * topk * K_u4;
    const uint4* entries_u4 = reinterpret_cast<const uint4*>(entries);

    for (int k = 0; k < topk; ++k) {
        uint4 v = entries_u4[tok_base + static_cast<int64_t>(k) * K_u4 + vec_idx];
        const __nv_bfloat162* pv = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(pv[0]);
        float2 f1 = __bfloat1622float2(pv[1]);
        float2 f2 = __bfloat1622float2(pv[2]);
        float2 f3 = __bfloat1622float2(pv[3]);
        acc[0] += f0.x; acc[1] += f0.y;
        acc[2] += f1.x; acc[3] += f1.y;
        acc[4] += f2.x; acc[5] += f2.y;
        acc[6] += f3.x; acc[7] += f3.y;
    }

    uint4 out_v;
    __nv_bfloat162* po = reinterpret_cast<__nv_bfloat162*>(&out_v);
    po[0] = __floats2bfloat162_rn(acc[0] * routed_scaling_factor, acc[1] * routed_scaling_factor);
    po[1] = __floats2bfloat162_rn(acc[2] * routed_scaling_factor, acc[3] * routed_scaling_factor);
    po[2] = __floats2bfloat162_rn(acc[4] * routed_scaling_factor, acc[5] * routed_scaling_factor);
    po[3] = __floats2bfloat162_rn(acc[6] * routed_scaling_factor, acc[7] * routed_scaling_factor);

    uint4* out_u4 = reinterpret_cast<uint4*>(out);
    out_u4[static_cast<int64_t>(t) * K_u4 + vec_idx] = out_v;
}

}  // namespace

extern "C" int moe_wave_bf16_launch(
    const void* hidden_ptr,
    const void* w13_ptr,
    const void* w2_ptr,
    const int32_t* sp,
    const float* twp,
    int32_t* cntp,
    int32_t* tokp,
    int32_t* fip,
    void* inter_ptr,
    void* out_entries_ptr,
    int T,
    int K,
    int E,
    int I,
    int topk,
    int variant,
    void* stream_ptr) {
    if (T <= 0 || T > MAX_TOK || E <= 0 || E > MAX_SLOTS) return -1;
    if (I <= 0 || I > 1024 || (I % 8) != 0 || (K % 8) != 0) return -2;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const auto* hp = reinterpret_cast<const __nv_bfloat16*>(hidden_ptr);
    const auto* w13p = reinterpret_cast<const __nv_bfloat16*>(w13_ptr);
    const auto* w2p = reinterpret_cast<const __nv_bfloat16*>(w2_ptr);
    auto* ip = reinterpret_cast<__nv_bfloat16*>(inter_ptr);
    auto* op = reinterpret_cast<__nv_bfloat16*>(out_entries_ptr);

    // Step 0: route slots -> per-slot active list
    build_slot_routing_kernel<<<1, 32, 0, stream>>>(sp, cntp, tokp, fip, T, topk, E);

    // Step 1 & Step 2 dispatch by variant
    switch (variant) {
        case 0: {  // w4, r1, ldcs
            dim3 g1((I + 4 - 1) / 4, E);
            dim3 g2((K + 4 - 1) / 4, E);
            moe_fused_w13_silu_kernel<4, 1, true><<<g1, 128, 0, stream>>>(hp, w13p, cntp, tokp, fip, ip, I, K);
            moe_fused_w2_kernel<4, 1, true><<<g2, 128, 0, stream>>>(ip, w2p, twp, cntp, fip, op, I, K);
            break;
        }
        case 1: {  // w4, r2, ldcs
            dim3 g1((I + 8 - 1) / 8, E);
            dim3 g2((K + 8 - 1) / 8, E);
            moe_fused_w13_silu_kernel<4, 2, true><<<g1, 128, 0, stream>>>(hp, w13p, cntp, tokp, fip, ip, I, K);
            moe_fused_w2_kernel<4, 2, true><<<g2, 128, 0, stream>>>(ip, w2p, twp, cntp, fip, op, I, K);
            break;
        }
        case 2: {  // w4, r4, ldcs
            dim3 g1((I + 16 - 1) / 16, E);
            dim3 g2((K + 16 - 1) / 16, E);
            moe_fused_w13_silu_kernel<4, 4, true><<<g1, 128, 0, stream>>>(hp, w13p, cntp, tokp, fip, ip, I, K);
            moe_fused_w2_kernel<4, 4, true><<<g2, 128, 0, stream>>>(ip, w2p, twp, cntp, fip, op, I, K);
            break;
        }
        case 3: {  // w8, r1, ldcs
            dim3 g1((I + 8 - 1) / 8, E);
            dim3 g2((K + 8 - 1) / 8, E);
            moe_fused_w13_silu_kernel<8, 1, true><<<g1, 256, 0, stream>>>(hp, w13p, cntp, tokp, fip, ip, I, K);
            moe_fused_w2_kernel<8, 1, true><<<g2, 256, 0, stream>>>(ip, w2p, twp, cntp, fip, op, I, K);
            break;
        }
        case 4: {  // w8, r2, ldcs
            dim3 g1((I + 16 - 1) / 16, E);
            dim3 g2((K + 16 - 1) / 16, E);
            moe_fused_w13_silu_kernel<8, 2, true><<<g1, 256, 0, stream>>>(hp, w13p, cntp, tokp, fip, ip, I, K);
            moe_fused_w2_kernel<8, 2, true><<<g2, 256, 0, stream>>>(ip, w2p, twp, cntp, fip, op, I, K);
            break;
        }
        case 5: {  // w4, r2, ldnc (cached)
            dim3 g1((I + 8 - 1) / 8, E);
            dim3 g2((K + 8 - 1) / 8, E);
            moe_fused_w13_silu_kernel<4, 2, false><<<g1, 128, 0, stream>>>(hp, w13p, cntp, tokp, fip, ip, I, K);
            moe_fused_w2_kernel<4, 2, false><<<g2, 128, 0, stream>>>(ip, w2p, twp, cntp, fip, op, I, K);
            break;
        }
        default:
            return -3;
    }
    return static_cast<int>(cudaGetLastError());
}

extern "C" int moe_combine_bf16_launch(
    const void* entries_ptr,
    void* out_ptr,
    int T,
    int topk,
    int K,
    float routed_scaling_factor,
    void* stream_ptr) {
    if (T <= 0 || topk <= 0 || (K % 8) != 0) return -1;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int K_u4 = K >> 3;
    const int threads = 256;
    dim3 grid(T, (K_u4 + threads - 1) / threads);
    moe_combine_topk_bf16_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(entries_ptr),
        reinterpret_cast<__nv_bfloat16*>(out_ptr),
        topk,
        K,
        routed_scaling_factor);
    return static_cast<int>(cudaGetLastError());
}

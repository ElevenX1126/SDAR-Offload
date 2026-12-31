"""Runs a paged forward step: page in, the wave's GEMMs, merge and finish per the runner
contract.

``EagerExecutor`` decides residency on the host and serves any step, in as many waves as it
needs. ``DeviceExecutor`` decides and pages on the GPU without a host sync, so CUDA graphs can
capture it; it serves the steps whose routed entries fit the K slots (one wave), which covers
decode up to ``K // top_k`` requests. Both finish through the same contract.

Cache-aware routing (edgemoe boundary_swap, cdwv_smoe_v1): when ``SDAR_BOUNDARY_SWAP`` is
``b_only`` or ``all``, a missing near-boundary expert of a fused decode forward is swapped
with a resident near-boundary candidate, so it does not page in.  ``b_only`` substitutes the
draft rows (positions 4..7), ``all`` substitutes every row of the fused forward (0..7).
"""

from __future__ import annotations

import ctypes
import os
from time import perf_counter
from typing import Optional

import torch

from sglang.srt.layers.moe.paged_experts import ssd_benchmark
from sglang.srt.layers.moe.paged_experts.residency import (
    DeviceResidency,
    LRUPolicy,
    plan_waves,
)
from sglang.srt.layers.moe.paged_experts.runners import (
    RunnerContract,
    TritonContract,
    run_on_slots,
    runner_of,
)
from sglang.srt.layers.moe.paged_experts.store import HostExpertStore


BLOCK = 4  # SDAR b4 block size; a fused forward has 2 * BLOCK rows
_FAST_MAX_T = 16
_FAST_MAX_E = 256
_FAST_MAX_K = 16


def _load_opt5a_lib():
    so_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_opt5a_route.so")
    if not os.path.exists(so_path):
        return None
    lib = ctypes.CDLL(so_path)
    lib.opt5a_greedy_swap.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.opt5a_greedy_swap.restype = ctypes.c_int

    lib.opt5a_unique_i32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.opt5a_unique_i32.restype = ctypes.c_int

    lib.opt5a_map_slots.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.opt5a_map_slots.restype = ctypes.c_int

    lib.opt5a_map_hit_miss.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.opt5a_map_hit_miss.restype = None

    # 1ms startup 0-ULP self-check: verify host PyTorch CPU sum reduction order matches
    # _opt5a_route.so (sum_neon4) on len=4 and len=8; if on a different SIMD ISA/PyTorch,
    # disable C greedy_swap safely instead of drifting silently by 1 ULP.
    try:
        g = torch.Generator(device="cpu")
        g.manual_seed(20261229)
        c_res = (ctypes.c_int32 * 32)(*range(32))
        c_dist = (ctypes.c_int32 * 128)()
        c_ch = (ctypes.c_int32 * 128)()
        c_meta = (ctypes.c_int32 * 4)()
        c_pool = (ctypes.c_int32 * 128)()
        c_nsum = (ctypes.c_double * 1)()
        out_ids = torch.empty((8, 8), dtype=torch.int32, device="cpu")
        out_w = torch.empty((8, 8), dtype=torch.float32, device="cpu")
        dummy_ow = torch.zeros((8, 8), dtype=torch.float32, device="cpu")
        for T_chk in (4, 8):
            lg = torch.randn((T_chk, 128), generator=g, dtype=torch.float32, device="cpu")
            sc = torch.softmax(lg, dim=-1).contiguous()
            vals, tid = sc.topk(8, dim=-1)
            tid_i32 = tid.to(torch.int32).contiguous()
            lib.opt5a_greedy_swap(
                sc.data_ptr(), tid_i32.data_ptr(), dummy_ow.data_ptr(),
                T_chk, 128, 8, 4,
                ctypes.addressof(c_res), 32,
                1, 0.018 if T_chk == 4 else 0.007, 16, 0, 1.0,
                out_ids.data_ptr(), out_w.data_ptr(),
                ctypes.addressof(c_dist), ctypes.addressof(c_ch),
                ctypes.addressof(c_meta), ctypes.addressof(c_pool),
                ctypes.addressof(c_nsum),
            )
            ref_nsum = float(sum(sc[t, sorted(tid_i32[t].tolist())].sum() for t in range(T_chk)))
            if c_nsum[0] != ref_nsum:
                return None
    except Exception:
        return None
    return lib


_OPT5A_LIB = _load_opt5a_lib()


def boundary_swap(topk_ids, topk_weights, logits, resident, mode, alpha=0.42, denoise=False):
    """Substitute missing near-boundary experts with resident near-boundary candidates.

    ``topk_ids`` [T, 8] long, ``topk_weights`` [T, 8] float, ``logits`` [T, E] float,
    ``resident`` a set of resident expert ids (real experts only), ``mode`` one of
    ``b_only`` / ``all``.  Returns ``(new_ids [T,8], new_weights [T,8])`` with the native
    route unchanged when the forward is not a fused decode forward or no swap applies.

    The tensors are tiny ([8,128] per fused forward), so the whole swap runs on CPU after
    one bulk device->host copy.  This avoids the per-``.item()`` GPU sync that dominated
    the earlier reference loop, and it works for any T / E shape.
    """
    T = topk_ids.shape[0]
    if T == 2 * BLOCK:
        if mode == "b_only":
            mask = [False] * BLOCK + [True] * BLOCK
        elif mode == "all":
            mask = [True] * (2 * BLOCK)
        else:
            return topk_ids, topk_weights
    elif denoise and T == BLOCK:
        mask = [True] * BLOCK
    else:
        return topk_ids, topk_weights

    hi = 1.0 + alpha
    lo = 1.0 - alpha
    E = logits.shape[1]
    top_k = topk_ids.shape[1]

    # one bulk device->host copy, then pure-CPU work (no per-item GPU sync).
    lc = logits.float().cpu()
    sc = torch.softmax(lc, dim=-1)
    order = torch.argsort(lc, dim=-1, descending=True, stable=True)
    ninth = order[:, top_k]
    ninth_score = sc.gather(1, ninth.unsqueeze(1)).squeeze(1)

    ids = topk_ids.cpu().tolist()
    wts = topk_weights.cpu().tolist()
    new_ids = [list(row) for row in ids]
    new_weights = [list(row) for row in wts]

    for t in range(T):
        if not mask[t]:
            continue
        native = [e for e in ids[t] if 0 <= e < E]
        s_t = sc[t]
        l_t = lc[t]
        thr = ninth_score[t].item()
        low = [e for e in native if e not in resident and s_t[e].item() < hi * thr]
        cand = [e for e in resident if e not in native and s_t[e].item() >= lo * thr]
        n = min(len(low), len(cand))
        if n == 0:
            continue
        low_sorted = sorted(low, key=lambda e: s_t[e].item())
        cand_sorted = sorted(cand, key=lambda e: l_t[e].item(), reverse=True)
        mapping = dict(zip(low_sorted[:n], cand_sorted[:n]))
        new_native = [mapping.get(e, e) for e in native]
        new_native = sorted(new_native, key=lambda e: l_t[e].item(), reverse=True)
        new_ids[t] = new_native
        w = s_t[new_native]
        new_weights[t] = (w / w.sum()).tolist()

    return (
        torch.tensor(new_ids, dtype=topk_ids.dtype, device=topk_ids.device),
        torch.tensor(new_weights, dtype=topk_weights.dtype, device=topk_weights.device),
    )


def boundary_swap_vec(topk_ids, topk_weights, logits, resident, mode, alpha=0.42, denoise=False):
    """Identical logic/tie-breaking to boundary_swap; only replaces per-element .item() with one .tolist()."""
    T = topk_ids.shape[0]
    if T == 2 * BLOCK:
        rows = [False] * BLOCK + [True] * BLOCK if mode == "b_only" else [True] * (2 * BLOCK)
    elif denoise and T == BLOCK:
        rows = [True] * BLOCK
    else:
        return topk_ids, topk_weights
    dev = topk_ids.device
    E = logits.shape[1]; K = topk_ids.shape[1]
    lc = logits.float().cpu()
    sc = torch.softmax(lc, dim=-1)
    order = torch.argsort(lc, dim=-1, descending=True, stable=True)
    ninth_score = sc.gather(1, order[:, K].unsqueeze(1)).squeeze(1)
    sc_rows = sc.tolist(); lc_rows = lc.tolist(); thr_rows = ninth_score.tolist()
    ids = topk_ids.cpu().tolist()
    wts = topk_weights.cpu().tolist()
    new_ids = [list(r) for r in ids]; new_weights = [list(r) for r in wts]
    hi, lo = 1.0 + alpha, 1.0 - alpha
    for t in range(T):
        if not rows[t]:
            continue
        s_t = sc_rows[t]; l_t = lc_rows[t]; thr = thr_rows[t]
        native = [e for e in ids[t] if 0 <= e < E]
        low = [e for e in native if e not in resident and s_t[e] < hi * thr]
        cand = [e for e in resident if e not in native and s_t[e] >= lo * thr]
        n = min(len(low), len(cand))
        if n == 0:
            continue
        low_sorted = sorted(low, key=lambda e: s_t[e])
        cand_sorted = sorted(cand, key=lambda e: l_t[e], reverse=True)
        mapping = dict(zip(low_sorted[:n], cand_sorted[:n]))
        new_native = [mapping.get(e, e) for e in native]
        new_native = sorted(new_native, key=lambda e: l_t[e], reverse=True)
        new_ids[t] = new_native
        w = sc[t][new_native]
        new_weights[t] = (w / w.sum()).tolist()
    return (torch.tensor(new_ids, dtype=topk_ids.dtype, device=dev),
            torch.tensor(new_weights, dtype=topk_weights.dtype, device=dev))


_LAST_DECISION: dict = {}
_LAYER_SCALE_CACHE = (None, None)


def _layer_lambda_scale(layer_id: int) -> float:
    global _LAYER_SCALE_CACHE
    spec = os.environ.get("SDAR_LAYER_LAMBDA_SCALE", "").strip()
    if not spec:
        return 1.0
    if _LAYER_SCALE_CACHE[0] != spec:
        table = {}
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            rng, val = part.split(":")
            scale = float(val)
            if "-" in rng:
                lo, hi = map(int, rng.split("-"))
                for i in range(lo, hi + 1):
                    table[i] = scale
            else:
                table[int(rng)] = scale
        _LAYER_SCALE_CACHE = (spec, table)
    return _LAYER_SCALE_CACHE[1].get(layer_id, 1.0)


def greedy_swap(topk_ids, topk_weights, logits, resident, mode, lam=0.01, cap=2, max_step=16,
                commit_exact=False, commit_weight=1.0, lam_t4=None):
    """Budgeted routing: pick a load set A, then take the top-K of (resident U A) per position.

    ``mode="lam"`` loads expert e while its gain (how much routing weight it preserves across
    every position that wants it) exceeds ``lam * native_sum``; ``mode="cap"`` loads at most
    ``cap`` experts per layer-forward.  The final route is the top-K of the pool by score, with
    the selected experts' own softmax scores renormalised, exactly as ``boundary_swap_vec`` does.
    """
    T = topk_ids.shape[0]
    if T not in (2 * BLOCK, BLOCK):
        return topk_ids, topk_weights
    dev = topk_ids.device
    E = logits.shape[1]
    K = topk_ids.shape[1]
    lc = logits.float().cpu()
    sc = torch.softmax(lc, dim=-1)
    ids = topk_ids.cpu().tolist()
    Ns = [set(e for e in row if 0 <= e < E) for row in ids]
    pool = set(resident)
    exact_commit = (mode == "lam" and commit_exact and T == 2 * BLOCK)
    if exact_commit:
        for t in range(BLOCK):
            pool.update(Ns[t])
        act_rows = list(range(BLOCK, T))
        native_sum = float(sum(sc[t, sorted(Ns[t])].sum() for t in act_rows if Ns[t]))
        cands = sorted((set().union(*Ns[BLOCK:]) if any(Ns[BLOCK:]) else set()) - pool)
        sc_act = sc[BLOCK:]
        row_w = None
    else:
        native_sum = float(sum(sc[t, sorted(Ns[t])].sum() for t in range(T) if Ns[t]))
        cands = sorted(set().union(*Ns) - resident) if any(Ns) else []
        sc_act = sc
        if mode == "lam" and T == 2 * BLOCK and commit_weight != 1.0:
            row_w = torch.tensor([float(commit_weight)] * BLOCK + [1.0] * BLOCK, dtype=sc.dtype)
        else:
            row_w = None
    limit = max_step if mode == "lam" else int(cap)
    eff_lam = lam_t4 if (lam_t4 is not None and T == BLOCK) else lam
    threshold = eff_lam * native_sum if mode == "lam" else 0.0   # cap: no price cutoff, only the budget
    chosen = []
    for _ in range(max(0, limit)):
        rem = [e for e in cands if e not in pool]
        if not rem or not pool:
            break
        pt = torch.tensor(sorted(pool), dtype=torch.long)
        kk = min(K, pt.numel())
        if kk >= K:
            cut = sc_act[:, pt].topk(K, dim=-1).values[:, -1]
        else:                       # pool smaller than K: every candidate enters
            cut = torch.full((sc_act.shape[0],), -1e9, dtype=sc.dtype)
        diff = torch.clamp(sc_act[:, torch.tensor(rem, dtype=torch.long)] - cut[:, None], min=0.0)
        gain = (diff * row_w[:, None]).sum(dim=0) if row_w is not None else diff.sum(dim=0)
        j = int(torch.argmax(gain))
        g = float(gain[j])
        if g <= 0.0 or g <= threshold:
            break
        pool.add(rem[j])
        chosen.append(rem[j])
    pt = torch.tensor(sorted(pool), dtype=torch.long)
    kk = min(K, pt.numel())
    vals, pos = sc[:, pt].topk(kk, dim=-1)
    new_ids = pt[pos]
    w = vals / vals.sum(dim=-1, keepdim=True)
    if kk < K:
        pad = K - kk
        new_ids = torch.cat([new_ids, torch.full((T, pad), -1, dtype=new_ids.dtype)], dim=1)
        w = torch.cat([w, torch.zeros((T, pad), dtype=w.dtype)], dim=1)
    if exact_commit:
        new_ids = new_ids.to(topk_ids.dtype)
        w = w.to(topk_weights.dtype)
        new_ids[:BLOCK] = topk_ids[:BLOCK].cpu()
        w[:BLOCK] = topk_weights[:BLOCK].cpu()
    _LAST_DECISION.clear()
    _LAST_DECISION.update(n_resident=len(resident), n_cands=len(cands),
                          n_chosen=len(chosen), chosen=sorted(chosen),
                          native_sum=native_sum)
    return (new_ids.to(dev).to(topk_ids.dtype), w.to(dev).to(topk_weights.dtype))


class EagerExecutor:
    def __init__(
        self,
        *,
        base_method,
        store: HostExpertStore,
        policy: LRUPolicy,
        contract: RunnerContract,
        num_experts: int,
        routed_scaling_factor: float,
        device_residency: Optional[DeviceResidency] = None,
    ):
        self.base_method = base_method
        self.store = store
        self.policy = policy
        self.contract = contract
        self.num_experts = num_experts
        self.routed_scaling_factor = routed_scaling_factor
        self.hit_first_mode = os.environ.get("SDAR_HIT_FIRST_MODE", "baseline")
        self.hit_first_min_hits = int(os.environ.get("SDAR_HIT_FIRST_MIN_HITS", "1"))
        self.hit_first_min_loads = int(os.environ.get("SDAR_HIT_FIRST_MIN_LOADS", "1"))
        self.hit_first_min_t = int(os.environ.get("SDAR_HIT_FIRST_MIN_T", "1"))
        # Shared with a DeviceExecutor, whose steps (and graph replays) move it on the GPU.
        self.device_residency = device_residency
        ssd_benchmark.register_policy(policy, num_experts)

        # Opt-5A/Opt-4: lazily initialized per-layer pinned/GPU routing scratch buffers
        self._fast_inited = False
        self._fast_k = 0
        self._fast_dev = None
        self._fast_logits_dtype = None
        self._fast_weights_dtype = None
        self._pin_ids = None
        self._pin_ids_i64 = None
        self._pin_slots = None
        self._gpu_slots = None
        self._pin_new_ids = None
        self._pin_weights = None
        self._pin_weights_cast = None
        self._pin_orig_w = None
        self._gpu_weights = None
        self._pin_logits = None
        self._opt5a_dbg_printed = False
        # Opt-4 Hit-First split scratch buffers
        self._pin_hit_ids = None
        self._pin_miss_ids = None
        self._pin_hit_w = None
        self._pin_miss_w = None
        self._pin_keep_hit = None
        self._gpu_hit_ids = None
        self._gpu_miss_ids = None
        self._gpu_hit_w = None
        self._gpu_miss_w = None
        self._gpu_keep_hit = None
        self._c_miss_e = None
        self._triton_skips = None
        self._c_res = None
        self._c_dist = None
        self._c_chosen = None
        self._c_meta = None
        self._c_pool = None
        self._c_nsum = None
        self._c_we = None
        self._c_ws = None
        self._swap_cfg_key = None
        self._swap_cfg_val = None
        self._local_graphs = {}

    def _ensure_fast_bufs(self, device, K: int, logits_dtype, weights_dtype):
        E = self.num_experts
        if (
            not self._fast_inited
            or self._fast_k != K
            or self._fast_dev != device
        ):
            self._fast_k = K
            self._fast_dev = device
            self._pin_ids = torch.empty(
                (_FAST_MAX_T, K), dtype=torch.int32, device="cpu", pin_memory=True
            )
            self._pin_ids_i64 = torch.empty(
                (_FAST_MAX_T, K), dtype=torch.int64, device="cpu", pin_memory=True
            )
            self._pin_slots = torch.empty(
                (_FAST_MAX_T, K), dtype=torch.int32, device="cpu", pin_memory=True
            )
            self._gpu_slots = torch.empty((_FAST_MAX_T, K), dtype=torch.int32, device=device)
            self._pin_new_ids = torch.empty(
                (2 * BLOCK, K), dtype=torch.int32, device="cpu", pin_memory=True
            )
            self._pin_weights = torch.empty(
                (2 * BLOCK, K), dtype=torch.float32, device="cpu", pin_memory=True
            )
            self._pin_orig_w = torch.empty(
                (_FAST_MAX_T, K), dtype=torch.float32, device="cpu", pin_memory=True
            )
            self._pin_hit_ids = torch.empty(
                (_FAST_MAX_T, K), dtype=torch.int32, device="cpu", pin_memory=True
            )
            self._pin_miss_ids = torch.empty(
                (_FAST_MAX_T, K), dtype=torch.int32, device="cpu", pin_memory=True
            )
            self._pin_hit_w = torch.empty(
                (_FAST_MAX_T, K), dtype=torch.float32, device="cpu", pin_memory=True
            )
            self._pin_miss_w = torch.empty(
                (_FAST_MAX_T, K), dtype=torch.float32, device="cpu", pin_memory=True
            )
            self._pin_keep_hit = torch.empty(
                (_FAST_MAX_T, K, 1), dtype=torch.bool, device="cpu", pin_memory=True
            )
            self._gpu_hit_ids = torch.empty((_FAST_MAX_T, K), dtype=torch.int32, device=device)
            self._gpu_miss_ids = torch.empty((_FAST_MAX_T, K), dtype=torch.int32, device=device)
            self._gpu_hit_w = torch.empty((_FAST_MAX_T, K), dtype=torch.float32, device=device)
            self._gpu_miss_w = torch.empty((_FAST_MAX_T, K), dtype=torch.float32, device=device)
            self._gpu_keep_hit = torch.empty((_FAST_MAX_T, K, 1), dtype=torch.bool, device=device)
            self._c_res = (ctypes.c_int32 * E)()
            self._c_dist = (ctypes.c_int32 * E)()
            self._c_chosen = (ctypes.c_int32 * E)()
            self._c_meta = (ctypes.c_int32 * 4)()
            self._c_pool = (ctypes.c_int32 * E)()
            self._c_nsum = (ctypes.c_double * 1)()
            self._c_we = (ctypes.c_int32 * E)()
            self._c_ws = (ctypes.c_int32 * E)()
            self._c_miss_e = (ctypes.c_int32 * E)()
            self._fast_inited = True
        if logits_dtype is not None and self._fast_logits_dtype != logits_dtype:
            self._fast_logits_dtype = logits_dtype
            self._pin_logits = torch.empty(
                (2 * BLOCK, E), dtype=logits_dtype, device="cpu", pin_memory=True
            )
        if weights_dtype is not None and self._fast_weights_dtype != weights_dtype:
            self._fast_weights_dtype = weights_dtype
            self._gpu_weights = torch.empty(
                (2 * BLOCK, K), dtype=weights_dtype, device=device
            )
            if weights_dtype != torch.float32:
                self._pin_weights_cast = torch.empty(
                    (2 * BLOCK, K), dtype=weights_dtype, device="cpu", pin_memory=True
                )
            else:
                self._pin_weights_cast = None

    def _get_lam_cfg(self, layer_id: int, mode: str):
        env = os.environ
        key = (
            mode,
            layer_id,
            env.get("SDAR_BOUNDARY_SWAP_LAMBDA", "0.01"),
            env.get("SDAR_BOUNDARY_SWAP_LAMBDA_T4"),
            env.get("SDAR_BOUNDARY_SWAP_CAP", "2"),
            env.get("SDAR_LAMBDA_COMMIT_EXACT"),
            env.get("SDAR_LAMBDA_COMMIT_WEIGHT", "1.0"),
            env.get("SDAR_LAYER_LAMBDA_SCALE", ""),
            env.get("SDAR_SWAP_LOG"),
            env.get("SDAR_SWAP_DRYRUN"),
        )
        if self._swap_cfg_key != key:
            lscale = _layer_lambda_scale(layer_id)
            base_lam = float(key[2]) * lscale
            lam_t4 = (float(key[3]) * lscale) if key[3] else None
            self._swap_cfg_key = key
            self._swap_cfg_val = (
                base_lam,
                lam_t4,
                int(key[4]),
                key[5] == "1",
                float(key[6]),
                bool(key[8]),
                key[9] == "1",
            )
        return self._swap_cfg_val

    def run(self, layer, dispatch_output):
        if self.device_residency is not None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Paged experts: a captured decode batch routes more entries than the K "
                    "resident slots; capture batch sizes must stay at or below K // top_k"
                )
            self.device_residency.load_into(self.policy)
        out = self._run(layer, dispatch_output)
        if ssd_benchmark.tl_live:
            ssd_benchmark.mark("RETURN")
        if self.device_residency is not None:
            self.device_residency.store_from(self.policy)
        return out

    def _run(self, layer, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        topk_output = dispatch_output.topk_output
        topk_ids = topk_output.topk_ids
        topk_weights = topk_output.topk_weights

        pending_logits = ssd_benchmark.consume_logits()
        logits = (
            topk_output.router_logits
            if topk_output.router_logits is not None
            else pending_logits
        )
        mode = os.environ.get("SDAR_BOUNDARY_SWAP", "")
        tracing = ssd_benchmark.route_trace_enabled()

        T = topk_ids.shape[0]
        K = topk_ids.shape[1]
        E = self.num_experts
        dev = topk_ids.device

        if ssd_benchmark.tl_live:
            ssd_benchmark.mark(f"L|{layer.layer_id}|{T}")
        # Opt-5A C fast path handles decode steps (T <= 16) without altering execution path
        # when route tracing is enabled (trace snapshots CPU ids + cloned logits directly).
        can_fast = (
            _OPT5A_LIB is not None
            and T <= _FAST_MAX_T
            and E <= _FAST_MAX_E
            and K <= _FAST_MAX_K
            and topk_ids.dtype in (torch.int32, torch.int64)
        )

        ids_src_ptr = 0
        weights_from_pin = False
        distinct = None
        trace_ids_tensor = None

        if logits is not None and mode:
            if (
                can_fast
                and mode in ("lam", "cap")
                and T in (2 * BLOCK, BLOCK)
                and logits.dtype in (torch.bfloat16, torch.float32)
                and topk_weights.dtype in (torch.float32, torch.bfloat16)
            ):
                base_lam, lam_t4, cap_v, commit_exact, commit_weight, has_log, dryrun = (
                    self._get_lam_cfg(layer.layer_id, mode)
                )
                if not has_log and not dryrun:
                    self._ensure_fast_bufs(dev, K, logits.dtype, topk_weights.dtype)
                    # Single fused GPU->CPU sync for logits (+ orig weights if commit_exact) + topk_ids.
                    pin_lg = self._pin_logits[:T]
                    pin_lg.copy_(logits, non_blocking=True)
                    if commit_exact and mode == "lam" and T == 2 * BLOCK:
                        self._pin_orig_w[:T].copy_(topk_weights, non_blocking=True)
                    pin_id = self._pin_ids[:T]
                    if topk_ids.dtype == torch.int32:
                        pin_id.copy_(topk_ids, non_blocking=False)
                    else:
                        pin_id64 = self._pin_ids_i64[:T]
                        pin_id64.copy_(topk_ids, non_blocking=False)
                        pin_id.copy_(pin_id64)

                    if ssd_benchmark.tl_live:
                        ssd_benchmark.mark("CPU")
                    lc = pin_lg.float() if pin_lg.dtype != torch.float32 else pin_lg
                    sc = torch.softmax(lc, dim=-1)

                    c_res = self._c_res
                    n_res = 0
                    for e in self.policy.resident:
                        if e < E:
                            c_res[n_res] = e
                            n_res += 1

                    eff_lam = lam_t4 if (lam_t4 is not None and T == BLOCK) else base_lam
                    limit = 16 if mode == "lam" else cap_v
                    n_dist = _OPT5A_LIB.opt5a_greedy_swap(
                        sc.data_ptr(),
                        pin_id.data_ptr(),
                        self._pin_orig_w.data_ptr(),
                        T,
                        E,
                        K,
                        BLOCK,
                        ctypes.addressof(c_res),
                        n_res,
                        1 if mode == "lam" else 0,
                        float(eff_lam),
                        int(limit),
                        1 if commit_exact else 0,
                        float(commit_weight),
                        self._pin_new_ids.data_ptr(),
                        self._pin_weights.data_ptr(),
                        ctypes.addressof(self._c_dist),
                        ctypes.addressof(self._c_chosen),
                        ctypes.addressof(self._c_meta),
                        ctypes.addressof(self._c_pool),
                        ctypes.addressof(self._c_nsum),
                    )
                    tie_mask = self._c_meta[3]
                    if tie_mask:
                        _t_tie0 = perf_counter()
                        psize = self._c_meta[2]
                        pt = torch.tensor(self._c_pool[:psize], dtype=torch.long, device="cpu")
                        kk = min(K, psize)
                        _tie_rows = 0
                        for t in range(T):
                            if tie_mask & (1 << t):
                                _tie_rows += 1
                                vals, pos = sc[t, pt].topk(kk)
                                self._pin_new_ids[t, :kk] = pt[pos].to(torch.int32)
                                self._pin_weights[t, :kk] = vals / vals.sum()
                                if kk < K:
                                    self._pin_new_ids[t, kk:] = -1
                                    self._pin_weights[t, kk:] = 0.0
                        n_dist = _OPT5A_LIB.opt5a_unique_i32(
                            self._pin_new_ids.data_ptr(),
                            T * K,
                            E,
                            ctypes.addressof(self._c_dist),
                        )
                        ssd_benchmark.note_opt5a_tie(T, _tie_rows, perf_counter() - _t_tie0)
                    else:
                        ssd_benchmark.note_opt5a_tie(T, 0, 0.0)
                    distinct = self._c_dist[:n_dist]
                    ids_src_ptr = self._pin_new_ids.data_ptr()
                    weights_from_pin = True
                    if tracing:
                        trace_ids_tensor = self._pin_new_ids[:T].clone()
                    if not self._opt5a_dbg_printed and layer.layer_id == 0 and os.environ.get("SDAR_OPT5A_DEBUG") == "1":
                        self._opt5a_dbg_printed = True
                        print(f"[OPT5A] S2 C-fast ACTIVE: T={T} K={K} ids_dtype={topk_ids.dtype} w_dtype={topk_weights.dtype} lg_dtype={logits.dtype}", flush=True)

            if distinct is None:
                # Fallback to original Python swap path (prefill, tracing, log, dryrun, boundary_swap, etc.)
                resident = {e for e in self.policy.resident if e < E}
                if mode in ("lam", "cap"):
                    base_lam, lam_t4, cap_v, commit_exact, commit_weight, has_log, dryrun = (
                        self._get_lam_cfg(layer.layer_id, mode)
                    )
                    new_ids, new_weights = greedy_swap(
                        topk_ids,
                        topk_weights,
                        logits,
                        resident,
                        mode,
                        lam=base_lam,
                        cap=cap_v,
                        commit_exact=commit_exact,
                        commit_weight=commit_weight,
                        lam_t4=lam_t4,
                    )
                    if has_log:
                        import json as _json
                        with open(os.environ["SDAR_SWAP_LOG"], "a") as _fh:
                            _fh.write(
                                _json.dumps(
                                    dict(
                                        layer=layer.layer_id,
                                        T=int(topk_ids.shape[0]),
                                        mode=mode,
                                        **_LAST_DECISION,
                                    )
                                )
                                + "\n"
                            )
                    if dryrun:
                        new_ids, new_weights = topk_ids, topk_weights
                elif os.environ.get("SDAR_BOUNDARY_SWAP_IMPL") == "vec":
                    new_ids, new_weights = boundary_swap_vec(
                        topk_ids,
                        topk_weights,
                        logits,
                        resident,
                        mode,
                        alpha=float(os.environ.get("SDAR_BOUNDARY_SWAP_ALPHA", "0.42")),
                        denoise=os.environ.get("SDAR_BOUNDARY_SWAP_DENOISE") == "1",
                    )
                else:
                    new_ids, new_weights = boundary_swap(
                        topk_ids,
                        topk_weights,
                        logits,
                        resident,
                        mode,
                        alpha=float(os.environ.get("SDAR_BOUNDARY_SWAP_ALPHA", "0.42")),
                        denoise=os.environ.get("SDAR_BOUNDARY_SWAP_DENOISE") == "1",
                    )
                topk_ids = new_ids
                dispatch_output = dispatch_output._replace(
                    topk_output=topk_output._replace(
                        topk_ids=new_ids, topk_weights=new_weights
                    )
                )
        elif can_fast:
            # AR / no-swap fast path: copy tiny topk_ids (+ topk_weights when hit_first enabled)
            # to pinned CPU & run O(N) C unique.
            self._ensure_fast_bufs(dev, K, None, None)
            if self.hit_first_mode != "baseline" and topk_weights.dtype == torch.float32:
                self._pin_orig_w[:T].copy_(topk_weights, non_blocking=True)
            pin_id = self._pin_ids[:T]
            if topk_ids.dtype == torch.int32:
                pin_id.copy_(topk_ids, non_blocking=False)
            else:
                pin_id64 = self._pin_ids_i64[:T]
                pin_id64.copy_(topk_ids, non_blocking=False)
                pin_id.copy_(pin_id64)
            if ssd_benchmark.tl_live:
                ssd_benchmark.mark("CPU")
            n_dist = _OPT5A_LIB.opt5a_unique_i32(
                pin_id.data_ptr(), T * K, E, ctypes.addressof(self._c_dist)
            )
            distinct = self._c_dist[:n_dist]
            ids_src_ptr = pin_id.data_ptr()
            if tracing:
                trace_ids_tensor = pin_id.clone()
            if not self._opt5a_dbg_printed and layer.layer_id == 0 and os.environ.get("SDAR_OPT5A_DEBUG") == "1":
                self._opt5a_dbg_printed = True
                print(f"[OPT5A] AR C-fast ACTIVE: T={T} K={K} ids_dtype={topk_ids.dtype} hf={self.hit_first_mode}", flush=True)

        if distinct is None:
            distinct = [e for e in torch.unique(topk_ids).tolist() if e >= 0]

        ssd_benchmark.note_opt5a_path(bool(ids_src_ptr))
        resident_before = list(self.policy.resident.items()) if tracing else None
        merged = None
        if ssd_benchmark.tl_live:
            ssd_benchmark.mark("ROUTED")
        waves = plan_waves(policy=self.policy, distinct=distinct)
        if ssd_benchmark.tl_live:
            ssd_benchmark.mark(f"PLAN|{len(waves)}|{len(distinct)}|{sum(len(w.loads) for w in waves)}")
        resident_after = list(self.policy.resident.items()) if tracing else None
        ssd_benchmark.note_route(
            waves,
            layer.layer_id,
            distinct,
            topk_ids=(
                (trace_ids_tensor if trace_ids_tensor is not None else topk_ids)
                if tracing
                else None
            ),
            resident_before=resident_before,
            resident_after=resident_after,
            logits=logits,
        )

        local = None
        local_mode = ssd_benchmark.local_mode
        if (local_mode and ssd_benchmark.decode_active and ids_src_ptr and T in (1,4,8)
                and K == 8 and isinstance(self.contract, TritonContract)
                and topk_weights.dtype == torch.float32):
            if ssd_benchmark.local_warm and T not in self._local_graphs:
                from .local_moe import LocalMoE
                self._local_graphs[T] = LocalMoE(self,layer,dispatch_output,T,ssd_benchmark.local_max)
                ssd_benchmark.local_built += 1
            local = self._local_graphs.get(T)
        if ssd_benchmark.decode_active and len(waves) == 1:
            (wave,) = waves
            n_loads = len(wave.loads)
            n_hits = len(wave.experts) - n_loads
            if 0 < n_loads < len(wave.experts):
                split = (
                    self.hit_first_mode != "baseline"
                    and T >= self.hit_first_min_t
                    and n_hits >= self.hit_first_min_hits
                    and n_loads >= self.hit_first_min_loads
                )
                ssd_benchmark.note_hit_first_layer(split)
                if split:
                    if (
                        ids_src_ptr
                        and isinstance(self.contract, TritonContract)
                        and topk_weights.dtype == torch.float32
                    ):
                        w_src_ptr = (
                            self._pin_weights.data_ptr()
                            if weights_from_pin
                            else self._pin_orig_w.data_ptr()
                        )
                        return self._run_hit_first_fast(
                            layer, dispatch_output, wave, T, K, E, ids_src_ptr, w_src_ptr, local
                        )
                    if weights_from_pin:
                        gpu_w = self._gpu_weights[:T]
                        if self._pin_weights_cast is not None:
                            self._pin_weights_cast[:T].copy_(self._pin_weights[:T])
                            gpu_w.copy_(self._pin_weights_cast[:T], non_blocking=True)
                        else:
                            gpu_w.copy_(self._pin_weights[:T], non_blocking=True)
                        topk_ids = self._pin_new_ids[:T].to(dev, non_blocking=True)
                        dispatch_output = dispatch_output._replace(
                            topk_output=topk_output._replace(
                                topk_ids=topk_ids, topk_weights=gpu_w
                            )
                        )
                    merged = self._run_hit_first(layer, dispatch_output, topk_ids, wave)
                    waves = ()

        # Fast single-wave path (covers >99% of AR and S2 decode layers):
        # map logical experts -> GPU slots on CPU, launch tiny async H2D *before* page_in
        # so DMA overlaps with SSD I/O, then run GEMM + finish inside one wave_execution event.
        if ids_src_ptr and len(waves) == 1:
            (wave,) = waves
            c_we = self._c_we
            c_ws = self._c_ws
            n_wave = len(wave.experts)
            for i in range(n_wave):
                c_we[i] = wave.experts[i]
                c_ws[i] = wave.slots[i]
            has_masked = bool(
                _OPT5A_LIB.opt5a_map_slots(
                    ids_src_ptr,
                    T * K,
                    E,
                    ctypes.addressof(c_we),
                    ctypes.addressof(c_ws),
                    n_wave,
                    self._pin_slots.data_ptr(),
                )
            )
            slots = self._gpu_slots[:T]
            slots.copy_(self._pin_slots[:T], non_blocking=True)
            if weights_from_pin:
                gpu_w = self._gpu_weights[:T]
                if self._pin_weights_cast is not None:
                    self._pin_weights_cast[:T].copy_(self._pin_weights[:T])
                    gpu_w.copy_(self._pin_weights_cast[:T], non_blocking=True)
                else:
                    gpu_w.copy_(self._pin_weights[:T], non_blocking=True)
                dispatch_output = dispatch_output._replace(
                    topk_output=topk_output._replace(topk_weights=gpu_w)
                )
            with ssd_benchmark.page_in():
                self.store.page_in(layer=layer, loads=wave.loads)
            if ssd_benchmark.tl_live:
                ssd_benchmark.mark("SINGLE")
            with ssd_benchmark.wave_execution():
                if local is not None and local_mode>=2 and not has_masked:
                    local.x.copy_(dispatch_output.hidden_states)
                    local.slot_w.copy_(dispatch_output.topk_output.topk_weights)
                    if ssd_benchmark._batch_metrics is not None:
                        ssd_benchmark._batch_metrics.local_single += 1
                    return StandardCombineInput(hidden_states=local.play("single"))
                merged = run_on_slots(
                    self.base_method,
                    layer,
                    dispatch_output,
                    slots,
                    has_masked=has_masked,
                )
                return StandardCombineInput(
                    hidden_states=self.contract.finish(
                        merged=merged,
                        hidden_states=dispatch_output.hidden_states,
                        routed_scaling_factor=self.routed_scaling_factor,
                    )
                )

        # Multi-wave decode fallback when weights/ids came from C fast path
        if weights_from_pin and waves:
            gpu_w = self._gpu_weights[:T]
            if self._pin_weights_cast is not None:
                self._pin_weights_cast[:T].copy_(self._pin_weights[:T])
                gpu_w.copy_(self._pin_weights_cast[:T], non_blocking=True)
            else:
                gpu_w.copy_(self._pin_weights[:T], non_blocking=True)
            topk_ids = self._pin_new_ids[:T].to(dev, non_blocking=True)
            dispatch_output = dispatch_output._replace(
                topk_output=topk_output._replace(
                    topk_ids=topk_ids, topk_weights=gpu_w
                )
            )

        for wave in waves:
            with ssd_benchmark.page_in():
                self.store.page_in(layer=layer, loads=wave.loads)
            with ssd_benchmark.wave_execution():
                # Index E (and -1, which wraps to it) stays -1: padded routing entries are masked.
                to_slot = torch.full((E + 1,), -1, dtype=torch.int32)
                to_slot[wave.experts] = torch.tensor(wave.slots, dtype=torch.int32)
                slots = to_slot.to(topk_ids.device)[topk_ids]
                if len(waves) == 1:  # only padding is outside the wave
                    merged = run_on_slots(self.base_method, layer, dispatch_output, slots)
                    break
                merged = self.contract.run_wave(
                    base_method=self.base_method,
                    layer=layer,
                    dispatch_output=dispatch_output,
                    slots=slots,
                    merged=merged,
                )
        with ssd_benchmark.wave_execution():
            return StandardCombineInput(
                hidden_states=self.contract.finish(
                    merged=merged,
                    hidden_states=dispatch_output.hidden_states,
                    routed_scaling_factor=self.routed_scaling_factor,
                )
            )

    def _run_hit_first_fast(
        self, layer, dispatch_output, wave, T: int, K: int, E: int, ids_src_ptr: int, w_src_ptr: int, local=None
    ):
        """Opt-4 zero-overhead Hit-First path:
        1) Submit NVMe io_uring reads FIRST so disk I/O starts immediately.
        2) Build ready-to-run hit/miss slot + weight + keep_hit tensors on CPU in one C pass
           (eliminating 6 masked_fill kernels + 1 (miss_ids < 0) kernel + blocking map H2D).
        3) Launch hit_wave concurrently with NVMe read + copy_stream fill (overlap mode), or
           after wait_and_fill (serial ablation mode).
        4) Merge miss_wave + contract.finish inside one wave_execution event.
        """
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        # 1. Start NVMe reads immediately before CPU map prep.
        with ssd_benchmark.page_in():
            batch = self.store.submit_loads(wave.loads, queue_all=True)

        try:
            if self._triton_skips is None:
                cfg = runner_of(self.base_method, layer).config
                self._triton_skips = (
                    cfg.num_experts is None or cfg.num_experts != cfg.num_local_experts
                )
            c_we = self._c_we
            c_ws = self._c_ws
            n_wave = len(wave.experts)
            for i in range(n_wave):
                c_we[i] = wave.experts[i]
                c_ws[i] = wave.slots[i]
            c_me = self._c_miss_e
            n_miss = len(wave.loads)
            for i in range(n_miss):
                c_me[i] = wave.loads[i][0]

            if self._triton_skips:
                outside = -1
            else:
                # Safe fallback if runner does not skip -1: pick any hit slot so copy_stream never races.
                miss_set = {e for e, _ in wave.loads}
                outside = next(
                    s for e, s in zip(wave.experts, wave.slots) if e not in miss_set
                )

            _OPT5A_LIB.opt5a_map_hit_miss(
                ids_src_ptr,
                w_src_ptr,
                T * K,
                E,
                ctypes.addressof(c_we),
                ctypes.addressof(c_ws),
                n_wave,
                ctypes.addressof(c_me),
                n_miss,
                outside,
                self._pin_hit_ids.data_ptr(),
                self._pin_hit_w.data_ptr(),
                self._pin_miss_ids.data_ptr(),
                self._pin_miss_w.data_ptr(),
                self._pin_keep_hit.data_ptr(),
            )

            hit_ids = self._gpu_hit_ids[:T]
            hit_w = self._gpu_hit_w[:T]
            miss_ids = self._gpu_miss_ids[:T]
            miss_w = self._gpu_miss_w[:T]
            keep_hit = self._gpu_keep_hit[:T]
            hit_ids.copy_(self._pin_hit_ids[:T], non_blocking=True)
            hit_w.copy_(self._pin_hit_w[:T], non_blocking=True)
            miss_ids.copy_(self._pin_miss_ids[:T], non_blocking=True)
            miss_w.copy_(self._pin_miss_w[:T], non_blocking=True)
            keep_hit.copy_(self._pin_keep_hit[:T], non_blocking=True)

            topk_out = dispatch_output.topk_output
            hit_dispatch = dispatch_output._replace(
                topk_output=topk_out._replace(topk_ids=hit_ids, topk_weights=hit_w)
            )
            miss_dispatch = dispatch_output._replace(
                topk_output=topk_out._replace(topk_ids=miss_ids, topk_weights=miss_w)
            )

            if self.hit_first_mode == "serial":
                with ssd_benchmark.page_in():
                    self.store.wait_and_fill(layer, wave.loads, batch)

            if ssd_benchmark.tl_live:
                ssd_benchmark.mark("HOT")
            with ssd_benchmark.wave_execution():
                if local is not None:
                    local.x.copy_(dispatch_output.hidden_states)
                if local is not None and ssd_benchmark.local_mode>=3:
                    merged = local.play("hot")
                    if ssd_benchmark._batch_metrics is not None:
                        ssd_benchmark._batch_metrics.local_hot += 1
                else:
                    merged = self.base_method.apply(
                        layer=layer, dispatch_output=hit_dispatch
                    ).hidden_states
                    if local is not None:
                        local.hot_out.copy_(merged)

            if self.hit_first_mode == "overlap":
                with ssd_benchmark.page_in():
                    self.store.wait_and_fill(layer, wave.loads, batch)
        finally:
            if batch.pending:
                batch.cancel()

        if ssd_benchmark.tl_live:
            ssd_benchmark.mark("COLD")
        with ssd_benchmark.wave_execution():
            if local is not None:
                if ssd_benchmark._batch_metrics is not None:
                    ssd_benchmark._batch_metrics.local_cold += 1
                return StandardCombineInput(hidden_states=local.play("cold"))
            partial_miss = self.base_method.apply(
                layer=layer, dispatch_output=miss_dispatch
            ).hidden_states
            torch.where(keep_hit, merged, partial_miss, out=merged)
            return StandardCombineInput(
                hidden_states=self.contract.finish(
                    merged=merged,
                    hidden_states=dispatch_output.hidden_states,
                    routed_scaling_factor=self.routed_scaling_factor,
                )
            )

    def _run_hit_first(self, layer, dispatch_output, topk_ids, wave):
        # Both split modes prepare identical slot maps before issuing reads.
        miss_slots = dict(wave.loads)
        hit_pairs = [
            (expert, slot)
            for expert, slot in zip(wave.experts, wave.slots, strict=True)
            if expert not in miss_slots
        ]
        with ssd_benchmark.wave_execution():
            maps = torch.full((2, self.num_experts + 1), -1, dtype=torch.int32)
            for row, pairs in enumerate((hit_pairs, wave.loads)):
                experts, slots = zip(*pairs, strict=True)
                maps[row, list(experts)] = torch.tensor(slots, dtype=torch.int32)
            hit_ids, miss_ids = maps.to(topk_ids.device)[:, topk_ids].unbind()

        with ssd_benchmark.page_in():
            batch = self.store.submit_loads(wave.loads, queue_all=True)
        try:
            if self.hit_first_mode == "serial":
                with ssd_benchmark.page_in():
                    self.store.wait_and_fill(layer, wave.loads, batch)
            with ssd_benchmark.wave_execution():
                merged = self.contract.run_wave(
                    base_method=self.base_method,
                    layer=layer,
                    dispatch_output=dispatch_output,
                    slots=hit_ids,
                    merged=None,
                )
            if self.hit_first_mode == "overlap":
                with ssd_benchmark.page_in():
                    self.store.wait_and_fill(layer, wave.loads, batch)
        finally:
            if batch.pending:
                batch.cancel()
        with ssd_benchmark.wave_execution():
            return self.contract.run_wave(
                base_method=self.base_method,
                layer=layer,
                dispatch_output=dispatch_output,
                slots=miss_ids,
                merged=merged,
            )


class DeviceExecutor:
    """One wave, decided and paged on the GPU: a step with at most K routed entries needs at
    most K distinct experts, so they all fit the slots at once."""

    def __init__(
        self,
        *,
        base_method,
        store: HostExpertStore,
        residency: DeviceResidency,
        contract: RunnerContract,
        routed_scaling_factor: float,
    ):
        self.base_method = base_method
        self.store = store
        self.residency = residency
        self.contract = contract
        self.routed_scaling_factor = routed_scaling_factor

    def run(self, layer, dispatch_output):
        from sglang.kernels.ops.moe.paged_experts import paged_experts_decide
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        r = self.residency
        topk_ids = dispatch_output.topk_output.topk_ids
        paged_experts_decide(
            topk_ids.flatten().to(torch.int32),
            r.step,
            r.slot_expert,
            r.expert_slot,
            r.slot_lastuse,
            r.src,
            r.dst,
            r.count,
        )
        self.store.gather(src=r.src, dst=r.dst, count=r.count)
        # Every routed expert is now resident; padding (-1) stays masked.
        slots = r.expert_slot[topk_ids.clamp(min=0)].masked_fill(topk_ids < 0, -1)
        partial = run_on_slots(self.base_method, layer, dispatch_output, slots)
        return StandardCombineInput(
            hidden_states=self.contract.finish(
                merged=partial,
                hidden_states=dispatch_output.hidden_states,
                routed_scaling_factor=self.routed_scaling_factor,
            )
        )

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

import os
from typing import Optional

import torch

from sglang.srt.layers.moe.paged_experts import ssd_benchmark
from sglang.srt.layers.moe.paged_experts.residency import (
    DeviceResidency,
    LRUPolicy,
    plan_waves,
)
from sglang.srt.layers.moe.paged_experts.runners import RunnerContract, run_on_slots
from sglang.srt.layers.moe.paged_experts.store import HostExpertStore


BLOCK = 4  # SDAR b4 block size; a fused forward has 2 * BLOCK rows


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
        # Shared with a DeviceExecutor, whose steps (and graph replays) move it on the GPU.
        self.device_residency = device_residency
        ssd_benchmark.register_policy(policy, num_experts)

    def run(self, layer, dispatch_output):
        if self.device_residency is not None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Paged experts: a captured decode batch routes more entries than the K "
                    "resident slots; capture batch sizes must stay at or below K // top_k"
                )
            self.device_residency.load_into(self.policy)
        out = self._run(layer, dispatch_output)
        if self.device_residency is not None:
            self.device_residency.store_from(self.policy)
        return out

    def _run(self, layer, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        topk_output = dispatch_output.topk_output
        topk_ids = topk_output.topk_ids
        topk_weights = topk_output.topk_weights

        logits = ssd_benchmark.consume_logits()
        mode = os.environ.get("SDAR_BOUNDARY_SWAP", "")
        if logits is not None and mode:
            resident = {e for e in self.policy.resident if e < self.num_experts}
            if mode in ("lam", "cap"):
                _lscale = _layer_lambda_scale(layer.layer_id)
                _base_lam = float(os.environ.get("SDAR_BOUNDARY_SWAP_LAMBDA", "0.01"))
                _raw_t4 = os.environ.get("SDAR_BOUNDARY_SWAP_LAMBDA_T4")
                new_ids, new_weights = greedy_swap(
                    topk_ids, topk_weights, logits, resident, mode,
                    lam=_base_lam * _lscale,
                    cap=int(os.environ.get("SDAR_BOUNDARY_SWAP_CAP", "2")),
                    commit_exact=os.environ.get("SDAR_LAMBDA_COMMIT_EXACT") == "1",
                    commit_weight=float(os.environ.get("SDAR_LAMBDA_COMMIT_WEIGHT", "1.0")),
                    lam_t4=(float(_raw_t4) * _lscale if _raw_t4 else None),
                )
                if os.environ.get("SDAR_SWAP_LOG"):
                    import json as _json
                    with open(os.environ["SDAR_SWAP_LOG"], "a") as _fh:
                        _fh.write(_json.dumps(dict(
                            layer=layer.layer_id, T=int(topk_ids.shape[0]),
                            mode=mode, **_LAST_DECISION)) + "\n")
                if os.environ.get("SDAR_SWAP_DRYRUN") == "1":
                    new_ids, new_weights = topk_ids, topk_weights
            elif os.environ.get("SDAR_BOUNDARY_SWAP_IMPL") == "vec":
                new_ids, new_weights = boundary_swap_vec(
                    topk_ids, topk_weights, logits, resident, mode,
                    alpha=float(os.environ.get("SDAR_BOUNDARY_SWAP_ALPHA", "0.42")),
                    denoise=os.environ.get("SDAR_BOUNDARY_SWAP_DENOISE") == "1",
                )
            else:
                new_ids, new_weights = boundary_swap(
                    topk_ids, topk_weights, logits, resident, mode,
                    alpha=float(os.environ.get("SDAR_BOUNDARY_SWAP_ALPHA", "0.42")),
                    denoise=os.environ.get("SDAR_BOUNDARY_SWAP_DENOISE") == "1",
                )
            topk_ids = new_ids
            dispatch_output = dispatch_output._replace(
                topk_output=topk_output._replace(
                    topk_ids=new_ids, topk_weights=new_weights
                )
            )

        distinct = [e for e in torch.unique(topk_ids).tolist() if e >= 0]
        tracing = ssd_benchmark.route_trace_enabled()
        resident_before = list(self.policy.resident.items()) if tracing else None
        merged = None
        waves = plan_waves(policy=self.policy, distinct=distinct)
        resident_after = list(self.policy.resident.items()) if tracing else None
        ssd_benchmark.note_route(
            waves,
            layer.layer_id,
            distinct,
            topk_ids=topk_ids if tracing else None,
            resident_before=resident_before,
            resident_after=resident_after,
            logits=logits,
        )
        for wave in waves:
            with ssd_benchmark.page_in():
                self.store.page_in(layer=layer, loads=wave.loads)
            with ssd_benchmark.wave_execution():
                # Index E (and -1, which wraps to it) stays -1: padded routing entries are masked.
                to_slot = torch.full((self.num_experts + 1,), -1, dtype=torch.int32)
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

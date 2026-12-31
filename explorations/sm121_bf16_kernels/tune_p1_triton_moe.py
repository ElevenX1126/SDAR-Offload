#!/usr/bin/env python3
"""P1-A: Autotune SGLang 0.5.23 Triton fused_moe_kernel for GB10 BF16 (E=32, N=768, K=2048).

Generates an official SGLang-compatible config JSON:
    E=32,N=768,device_name=NVIDIA_GB10.json
Zero code invasiveness: works identically with both Eager and Local MoE CUDA Graph!
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F


def make_synthetic_slots(T: int, topk: int, E: int, active_experts: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate realistic routed slots [T, topk] with controlled distinct active experts (and -1 skips for split wave)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Choose active_experts distinct slots in [0, E)
    pool = torch.randperm(E, generator=g)[:active_experts].tolist()
    slots = torch.full((T, topk), -1, dtype=torch.int32)
    weights = torch.zeros((T, topk), dtype=torch.float32)

    if T == 1:
        k_use = min(topk, active_experts)
        for k in range(k_use):
            slots[0, k] = pool[k]
            weights[0, k] = 1.0 / k_use
    else:
        # Spread active experts across T tokens without repeating an expert within the same token
        for t in range(T):
            perm = torch.randperm(len(pool), generator=g).tolist()
            k_use = min(topk, len(pool))
            # For sparse miss_wave (active_experts < topk), only first k_use positions are active
            for k in range(k_use):
                slots[t, k] = pool[perm[k]]
            w = torch.rand(k_use, generator=g) + 0.1
            w = w / w.sum()
            weights[t, :k_use] = w

    return slots.cuda(), weights.cuda()


def bench_us(fn, warmup: int, iters: int, l2_flush: torch.Tensor | None) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    vals = []
    for _ in range(iters):
        if l2_flush is not None:
            l2_flush.zero_()
        st = torch.cuda.Event(enable_timing=True)
        ed = torch.cuda.Event(enable_timing=True)
        st.record()
        fn()
        ed.record()
        torch.cuda.synchronize()
        vals.append(st.elapsed_time(ed) * 1000.0)
    vals.sort()
    return vals[len(vals) // 2]


def run_triton_moe_once(
    invoke_fused_moe_kernel,
    moe_align_block_size,
    silu_and_mul,
    tl_bf16,
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    slots: torch.Tensor,
    weights: torch.Tensor,
    config: dict,
    c1: torch.Tensor,
    c2: torch.Tensor,
    c3: torch.Tensor,
):
    M, K = x.shape
    E, _, _ = w13.shape
    I = w2.shape[2]
    topk = slots.shape[1]

    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        slots, config["BLOCK_SIZE_M"], E, ignore_invalid_expert=True
    )
    invoke_fused_moe_kernel(
        x,
        w13,
        None,
        c1,
        None,
        None,
        None,
        weights,
        slots,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        False,
        topk,
        config,
        compute_type=tl_bf16,
        use_fp8_w8a8=False,
        use_int8_w8a8=False,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=False,
        block_shape=None,
        filter_expert=True,
    )
    silu_and_mul(c1.view(-1, 2 * I), c2.view(-1, I))
    invoke_fused_moe_kernel(
        c2,
        w2,
        None,
        c3,
        None,
        None,
        None,
        weights,
        slots,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        True,
        1,
        config,
        compute_type=tl_bf16,
        use_fp8_w8a8=False,
        use_int8_w8a8=False,
        use_int8_w8a16=False,
        use_int4_w4a16=False,
        per_channel_quant=False,
        block_shape=None,
        no_combine=True,
        filter_expert=True,
    )
    return c3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sglang-overlay",
        default="/path/to/sdar-workspace/runs/bf16-stage1-20261229/overlay",
    )
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--no-flush", action="store_true")
    ap.add_argument("--out-config", default="E=32,N=768,device_name=NVIDIA_GB10.json")
    ap.add_argument("--out-report", default="")
    args = ap.parse_args()

    if args.sglang_overlay and os.path.isdir(args.sglang_overlay):
        sys.path.insert(0, args.sglang_overlay)

    import triton.language as tl
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
        invoke_fused_moe_kernel,
        moe_align_block_size,
    )
    try:
        from sgl_kernel import silu_and_mul
    except Exception:
        from sglang.kernels.ops.activation.activation import silu_and_mul

    E, I, K, topk = 32, 768, 2048, 8
    dev = torch.cuda.get_device_name(0)
    print(f"Device: {dev} | Tuning Triton BF16 fused_moe for E={E}, N={I}, K={K}")

    torch.manual_seed(20261230)
    w13 = torch.randn(E, 2 * I, K, device="cuda", dtype=torch.bfloat16) * (K ** -0.5)
    w2 = torch.randn(E, K, I, device="cuda", dtype=torch.bfloat16) * (I ** -0.5)
    l2_flush = None if args.no_flush else torch.empty(12 * 1024 * 1024, device="cuda", dtype=torch.int32)

    default_cfg = {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 32,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "num_warps": 4,
        "num_stages": 3,
    }

    grid_cfgs = []
    for bm, bn, bk, gm, nw, ns in itertools.product(
        [16, 32],
        [32, 64, 128],
        [32, 64, 128],
        [1, 4],
        [2, 4, 8],
        [2, 3, 4],
    ):
        # Skip configurations that exceed shared memory or are nonsensical
        if bn * bk * 2 * ns > 120000:
            continue
        if bm == 32 and bn == 128 and bk == 128 and ns >= 4:
            continue
        grid_cfgs.append(
            {
                "BLOCK_SIZE_M": bm,
                "BLOCK_SIZE_N": bn,
                "BLOCK_SIZE_K": bk,
                "GROUP_SIZE_M": gm,
                "num_warps": nw,
                "num_stages": ns,
            }
        )
    print(f"Search space size: {len(grid_cfgs)} configs")

    # Tune key batch sizes used by SGLang config lookup ("1", "4", "8")
    # For each M, optimize weighted average across full + hit + miss wave profiles!
    workloads_by_m = {
        1: [("full8", 8, 0.32), ("hit6", 6, 0.68), ("miss2", 2, 0.68)],
        4: [("full18", 18, 0.59), ("hit15", 15, 0.41), ("miss3", 3, 0.41)],
        8: [("full26", 26, 0.24), ("hit22", 22, 0.76), ("miss4", 4, 0.76)],
    }

    best_config_json = {}
    full_report = {"device": dev, "default_cfg": default_cfg, "by_M": {}}

    for M, wloads in workloads_by_m.items():
        print(f"\n==================== Tuning M = {M} ====================")
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
        c1 = torch.empty((M, topk, 2 * I), device="cuda", dtype=torch.bfloat16)
        c2 = torch.empty((M, topk, I), device="cuda", dtype=torch.bfloat16)
        c3 = torch.empty((M, topk, K), device="cuda", dtype=torch.bfloat16)

        cases = []
        for idx, (wname, n_act, weight) in enumerate(wloads):
            slots, tw = make_synthetic_slots(M, topk, E, n_act, seed=100 * M + idx)
            ref = run_triton_moe_once(
                invoke_fused_moe_kernel, moe_align_block_size, silu_and_mul, tl.bfloat16,
                x, w13, w2, slots, tw, default_cfg, c1, c2, c3
            ).clone()
            # Zero masked rows in ref
            mask = (slots >= 0).unsqueeze(-1)
            ref = ref * mask
            cases.append((wname, n_act, weight, slots, tw, ref, mask))

        # Measure default
        def_scores = {}
        def_weighted = 0.0
        for wname, n_act, weight, slots, tw, ref, mask in cases:
            us = bench_us(
                lambda slots=slots, tw=tw: run_triton_moe_once(
                    invoke_fused_moe_kernel, moe_align_block_size, silu_and_mul, tl.bfloat16,
                    x, w13, w2, slots, tw, default_cfg, c1, c2, c3
                ),
                args.warmup, args.iters, l2_flush
            )
            def_scores[wname] = us
            def_weighted += us * weight
        print(f"  DEFAULT {default_cfg} -> weighted={def_weighted:.1f}us | {def_scores}")

        best_cfg = default_cfg
        best_weighted = def_weighted
        best_scores = def_scores
        top5 = []

        for ci, cfg in enumerate(grid_cfgs):
            try:
                scores = {}
                weighted = 0.0
                ok = True
                for wname, n_act, weight, slots, tw, ref, mask in cases:
                    out = run_triton_moe_once(
                        invoke_fused_moe_kernel, moe_align_block_size, silu_and_mul, tl.bfloat16,
                        x, w13, w2, slots, tw, cfg, c1, c2, c3
                    ) * mask
                    rel_diff = ((out.float() - ref.float()).pow(2).sum().sqrt() /
                                (ref.float().pow(2).sum().sqrt() + 1e-12)).item()
                    if rel_diff > 1e-2 or torch.isnan(out).any():
                        ok = False
                        break
                    us = bench_us(
                        lambda slots=slots, tw=tw, cfg=cfg: run_triton_moe_once(
                            invoke_fused_moe_kernel, moe_align_block_size, silu_and_mul, tl.bfloat16,
                            x, w13, w2, slots, tw, cfg, c1, c2, c3
                        ),
                        max(3, args.warmup // 2), max(8, args.iters // 2), l2_flush
                    )
                    scores[wname] = us
                    weighted += us * weight
                if not ok:
                    continue
                top5.append((weighted, cfg, scores))
                if weighted < best_weighted:
                    best_weighted = weighted
                    best_cfg = cfg
                    best_scores = scores
            except Exception:
                continue

        # Re-benchmark top 5 with full iterations for rock-solid ranking
        top5.sort(key=lambda t: t[0])
        refined = []
        for _, cfg, _ in top5[:5]:
            scores = {}
            weighted = 0.0
            for wname, n_act, weight, slots, tw, ref, mask in cases:
                us = bench_us(
                    lambda slots=slots, tw=tw, cfg=cfg: run_triton_moe_once(
                        invoke_fused_moe_kernel, moe_align_block_size, silu_and_mul, tl.bfloat16,
                        x, w13, w2, slots, tw, cfg, c1, c2, c3
                    ),
                    args.warmup, args.iters, l2_flush
                )
                scores[wname] = us
                weighted += us * weight
            refined.append((weighted, cfg, scores))
        refined.sort(key=lambda t: t[0])
        if refined and refined[0][0] < def_weighted:
            best_weighted, best_cfg, best_scores = refined[0]
        else:
            best_weighted, best_cfg, best_scores = def_weighted, default_cfg, def_scores

        gain_pct = (def_weighted - best_weighted) / def_weighted * 100.0
        print(f"  WINNER  {best_cfg}")
        print(f"          weighted={best_weighted:.1f}us (vs {def_weighted:.1f}us, {gain_pct:+.1f}%) | {best_scores}")
        best_config_json[str(M)] = best_cfg
        full_report["by_M"][str(M)] = {
            "default_weighted_us": def_weighted,
            "default_scores": def_scores,
            "best_weighted_us": best_weighted,
            "best_scores": best_scores,
            "best_cfg": best_cfg,
            "gain_pct": gain_pct,
        }

    # Also populate standard SGLang bucket keys (2 -> copy 1, 16 -> copy 8)
    best_config_json["2"] = best_config_json["1"]
    best_config_json["16"] = best_config_json["8"]

    with open(args.out_config, "w") as f:
        json.dump(best_config_json, f, indent=4, sort_keys=True)
    print(f"\nSaved SGLang GB10 BF16 Triton MoE config to: {args.out_config}")
    if args.out_report:
        with open(args.out_report, "w") as f:
            json.dump(full_report, f, indent=2)
        print(f"Saved detailed tuning report to: {args.out_report}")


if __name__ == "__main__":
    main()

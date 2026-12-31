#!/usr/bin/env python3
"""P1-B Microbenchmark: Head-to-head comparison of BF16 MoE Wave Kernels on GB10.

Compares across 6 realistic AR/SDAR decode wave profiles (E=32, I=768, K=2048, topk=8):
  1. SGLang Triton fused_moe (default config)
  2. SGLang Triton fused_moe (tuned GB10 JSON config, if provided)
  3. Custom 32-Slot Zero-Redundancy Fused GateUpSiLU + Down CUDA Kernels (moe_bf16_gb10.cu)

Verifies:
  - FP32 reference accuracy (max_abs, rel_l2, cosine)
  - Hit-First split-wave in-place equivalence (hit_wave + miss_wave == single full wave!)
  - 100% CUDA Graph capture & replay safety
  - Effective LPDDR5X DRAM bandwidth (GB/s vs 273 GB/s peak) & per-forward ms savings
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

VARIANTS = {
    0: "cu_w4_r1_cs",
    1: "cu_w4_r2_cs",
    2: "cu_w4_r4_cs",
    3: "cu_w8_r1_cs",
    4: "cu_w8_r2_cs",
    5: "cu_w4_r2_nc",
}


class MoeExt:
    def __init__(self, so_path: str):
        self.lib = ctypes.CDLL(so_path)
        self.lib.moe_wave_bf16_launch.argtypes = [
            ctypes.c_void_p,  # hidden
            ctypes.c_void_p,  # w13
            ctypes.c_void_p,  # w2
            ctypes.c_void_p,  # slots
            ctypes.c_void_p,  # weights
            ctypes.c_void_p,  # slot_cnt
            ctypes.c_void_p,  # slot_tok
            ctypes.c_void_p,  # slot_flat
            ctypes.c_void_p,  # inter
            ctypes.c_void_p,  # out_entries
            ctypes.c_int,     # T
            ctypes.c_int,     # K
            ctypes.c_int,     # E
            ctypes.c_int,     # I
            ctypes.c_int,     # topk
            ctypes.c_int,     # variant
            ctypes.c_void_p,  # stream
        ]
        self.lib.moe_wave_bf16_launch.restype = ctypes.c_int
        self.lib.moe_combine_bf16_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        self.lib.moe_combine_bf16_launch.restype = ctypes.c_int

    def moe_wave_bf16_inplace(
        self, hidden_states, w13, w2, slots, topk_weights,
        slot_cnt, slot_tok, slot_flat_idx, inter_buf, out_entries, variant
    ):
        T, K = hidden_states.shape
        E = w13.shape[0]
        I = w2.shape[2]
        topk = slots.shape[1]
        stream = torch.cuda.current_stream().cuda_stream
        rc = self.lib.moe_wave_bf16_launch(
            ctypes.c_void_p(hidden_states.data_ptr()),
            ctypes.c_void_p(w13.data_ptr()),
            ctypes.c_void_p(w2.data_ptr()),
            ctypes.c_void_p(slots.data_ptr()),
            ctypes.c_void_p(topk_weights.data_ptr()),
            ctypes.c_void_p(slot_cnt.data_ptr()),
            ctypes.c_void_p(slot_tok.data_ptr()),
            ctypes.c_void_p(slot_flat_idx.data_ptr()),
            ctypes.c_void_p(inter_buf.data_ptr()),
            ctypes.c_void_p(out_entries.data_ptr()),
            int(T), int(K), int(E), int(I), int(topk), int(variant),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"moe_wave_bf16_launch failed rc={rc}")

    def moe_combine_bf16_inplace(self, out_entries, out, routed_scaling_factor: float):
        T, topk, K = out_entries.shape
        stream = torch.cuda.current_stream().cuda_stream
        rc = self.lib.moe_combine_bf16_launch(
            ctypes.c_void_p(out_entries.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            int(T), int(topk), int(K), float(routed_scaling_factor),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"moe_combine_bf16_launch failed rc={rc}")


def build_extension(build_dir: str) -> MoeExt:
    src = str(Path(__file__).resolve().parent / "moe_bf16_gb10.cu")
    os.makedirs(build_dir, exist_ok=True)
    so_path = os.path.join(build_dir, "libmoe_bf16_gb10.so")
    maj, mn = torch.cuda.get_device_capability(0)
    nvcc = os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "nvcc")
    if not os.path.exists(nvcc):
        nvcc = "nvcc"
    last_err = None
    for arch in (f"{maj}{mn}", f"{maj}0"):
        cmd = [
            nvcc, "-O3", "-lineinfo", "-shared", "-Xcompiler", "-fPIC",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
            src, "-o", so_path,
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0:
            return MoeExt(so_path)
        last_err = res.stderr
    raise RuntimeError(f"nvcc compile failed:\n{last_err}")


def make_slots(T: int, topk: int, E: int, active_experts: int, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)
    pool = torch.randperm(E, generator=g)[:active_experts].tolist()
    slots = torch.full((T, topk), -1, dtype=torch.int32)
    weights = torch.zeros((T, topk), dtype=torch.float32)
    if T == 1:
        k_use = min(topk, active_experts)
        for k in range(k_use):
            slots[0, k] = pool[k]
            weights[0, k] = 1.0 / k_use
    else:
        for t in range(T):
            perm = torch.randperm(len(pool), generator=g).tolist()
            k_use = min(topk, len(pool))
            for k in range(k_use):
                slots[t, k] = pool[perm[k]]
            w = torch.rand(k_use, generator=g) + 0.1
            w = w / w.sum()
            weights[t, :k_use] = w
    return slots.cuda(), weights.cuda()


def fp32_moe_reference(x: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, slots: torch.Tensor, weights: torch.Tensor):
    T, K = x.shape
    topk = slots.shape[1]
    I = w2.shape[2]
    out = torch.zeros((T, K), device=x.device, dtype=torch.float32)
    x32 = x.float()
    slots_cpu = slots.cpu().tolist()
    weights_cpu = weights.cpu().tolist()
    for t in range(T):
        for k in range(topk):
            s = slots_cpu[t][k]
            if s < 0:
                continue
            g = F.linear(x32[t : t + 1], w13[s, :I, :].float())
            u = F.linear(x32[t : t + 1], w13[s, I:, :].float())
            inter = F.silu(g) * u
            y = F.linear(inter, w2[s].float()) * weights_cpu[t][k]
            out[t : t + 1] += y
    return out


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


def run_triton_full(
    invoke_fused_moe_kernel,
    moe_align_block_size,
    silu_and_mul,
    moe_combine_topk,
    tl_bf16,
    x, w13, w2, slots, weights, cfg, c1, c2, c3, out, has_masked: bool
):
    E = w13.shape[0]
    I = w2.shape[2]
    topk = slots.shape[1]
    sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
        slots, cfg["BLOCK_SIZE_M"], E, ignore_invalid_expert=True
    )
    invoke_fused_moe_kernel(
        x, w13, None, c1, None, None, None, weights, slots,
        sorted_token_ids, expert_ids, num_tokens_post_padded,
        False, topk, cfg,
        compute_type=tl_bf16,
        use_fp8_w8a8=False, use_int8_w8a8=False, use_int8_w8a16=False,
        use_int4_w4a16=False, per_channel_quant=False, block_shape=None,
        filter_expert=True,
    )
    silu_and_mul(c1.view(-1, 2 * I), c2.view(-1, I))
    invoke_fused_moe_kernel(
        c2, w2, None, c3, None, None, None, weights, slots,
        sorted_token_ids, expert_ids, num_tokens_post_padded,
        True, 1, cfg,
        compute_type=tl_bf16,
        use_fp8_w8a8=False, use_int8_w8a8=False, use_int8_w8a16=False,
        use_int4_w4a16=False, per_channel_quant=False, block_shape=None,
        no_combine=True, filter_expert=True,
    )
    if has_masked:
        c3.masked_fill_((slots < 0).unsqueeze(-1), 0)
    moe_combine_topk(intermediate_cache3=c3, out_hidden_states=out, routed_scaling_factor=1.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sglang-overlay",
        default="/path/to/sdar-workspace/runs/bf16-stage1-20261229/overlay",
    )
    ap.add_argument("--tuned-json", default="")
    ap.add_argument("--build-dir", default="/tmp/moe_bf16_gb10_build")
    ap.add_argument("--warmup", type=int, default=12)
    ap.add_argument("--iters", type=int, default=35)
    ap.add_argument("--no-flush", action="store_true")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    if args.sglang_overlay and os.path.isdir(args.sglang_overlay):
        sys.path.insert(0, args.sglang_overlay)

    import triton.language as tl
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
        invoke_fused_moe_kernel,
        moe_align_block_size,
        moe_combine_topk,
    )
    try:
        from sgl_kernel import silu_and_mul
    except Exception:
        from sglang.kernels.ops.activation.activation import silu_and_mul

    t0 = time.time()
    ext = build_extension(args.build_dir)
    print(f"Device: {torch.cuda.get_device_name(0)} | Extension built in {time.time() - t0:.2f}s")

    E, I, K, topk = 32, 768, 2048, 8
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
    tuned_cfgs = None
    if args.tuned_json and os.path.isfile(args.tuned_json):
        tuned_cfgs = json.load(open(args.tuned_json))
        print(f"Loaded tuned Triton JSON from {args.tuned_json}")

    # Shared preallocated workspaces for custom CUDA MoE (zero dynamic alloc)
    slot_cnt = torch.empty(E, device="cuda", dtype=torch.int32)
    slot_tok = torch.empty((E, 8), device="cuda", dtype=torch.int32)
    slot_flat = torch.empty((E, 8), device="cuda", dtype=torch.int32)

    profiles = [
        ("AR_full8", 1, 8, False),
        ("AR_hit6", 1, 6, True),
        ("AR_miss2", 1, 2, True),
        ("S2_T4_full18", 4, 18, False),
        ("S2_T4_miss3", 4, 3, True),
        ("S2_T8_full26", 8, 26, False),
        ("S2_T8_miss4", 8, 4, True),
    ]

    report = {"device": torch.cuda.get_device_name(0), "profiles": {}}

    for pname, T, n_act, has_masked in profiles:
        x = torch.randn(T, K, device="cuda", dtype=torch.bfloat16) * 0.5
        slots, weights = make_slots(T, topk, E, n_act, seed=1000 + T * 37 + n_act)
        uniq_active = int((slots >= 0).sum().item())
        distinct_slots = len(set(s for s in slots.cpu().flatten().tolist() if s >= 0))
        expert_bytes = distinct_slots * (3 * I * K * 2)  # exact unique expert weight bytes

        ref_fp32 = fp32_moe_reference(x, w13, w2, slots, weights)

        # Triton buffers
        c1 = torch.empty((T, topk, 2 * I), device="cuda", dtype=torch.bfloat16)
        c2 = torch.empty((T, topk, I), device="cuda", dtype=torch.bfloat16)
        c3 = torch.zeros((T, topk, K), device="cuda", dtype=torch.bfloat16)
        out_tr = torch.empty((T, K), device="cuda", dtype=torch.bfloat16)

        # 1. Triton default
        out_def = run_triton_full(
            invoke_fused_moe_kernel, moe_align_block_size, silu_and_mul, moe_combine_topk, tl.bfloat16,
            x, w13, w2, slots, weights, default_cfg, c1, c2, c3, out_tr, has_masked
        ).clone()
        t_def = bench_us(
            lambda: run_triton_full(
                invoke_fused_moe_kernel, moe_align_block_size, silu_and_mul, moe_combine_topk, tl.bfloat16,
                x, w13, w2, slots, weights, default_cfg, c1, c2, c3, out_tr, has_masked
            ),
            args.warmup, args.iters, l2_flush,
        )
        bw_def = (expert_bytes / 1e9) / (t_def / 1e6)

        # 2. Triton tuned (if available)
        t_tuned = None
        if tuned_cfgs and str(T) in tuned_cfgs:
            tcfg = tuned_cfgs[str(T)]
            t_tuned = bench_us(
                lambda: run_triton_full(
                    invoke_fused_moe_kernel, moe_align_block_size, silu_and_mul, moe_combine_topk, tl.bfloat16,
                    x, w13, w2, slots, weights, tcfg, c1, c2, c3, out_tr, has_masked
                ),
                args.warmup, args.iters, l2_flush,
            )

        # 3. Custom CUDA 32-Slot Fused MoE
        inter_buf = torch.empty((T * topk, I), device="cuda", dtype=torch.bfloat16)
        out_entries = torch.zeros((T, topk, K), device="cuda", dtype=torch.bfloat16)
        out_cu = torch.empty((T, K), device="cuda", dtype=torch.bfloat16)

        best_vname = None
        best_vid = -1
        best_us = 1e18
        cand_map = {"triton_default": {"us": t_def, "gbps": bw_def}}
        if t_tuned is not None:
            cand_map["triton_tuned"] = {"us": t_tuned, "gbps": (expert_bytes / 1e9) / (t_tuned / 1e6)}

        for vid, vname in VARIANTS.items():
            if has_masked:
                out_entries.zero_()
            ext.moe_wave_bf16_inplace(
                x, w13, w2, slots, weights,
                slot_cnt, slot_tok, slot_flat, inter_buf, out_entries, vid
            )
            ext.moe_combine_bf16_inplace(out_entries, out_cu, 1.0)
            rel_l2 = ((out_cu.float() - ref_fp32).pow(2).sum().sqrt() /
                      (ref_fp32.pow(2).sum().sqrt() + 1e-12)).item()
            cos = F.cosine_similarity(out_cu.float().flatten(), ref_fp32.flatten(), dim=0).item()
            max_vs_tr = (out_cu.float() - out_def.float()).abs().max().item()

            def _run_cu(vid=vid):
                ext.moe_wave_bf16_inplace(
                    x, w13, w2, slots, weights,
                    slot_cnt, slot_tok, slot_flat, inter_buf, out_entries, vid
                )
                ext.moe_combine_bf16_inplace(out_entries, out_cu, 1.0)

            t_cu = bench_us(_run_cu, args.warmup, args.iters, l2_flush)
            bw_cu = (expert_bytes / 1e9) / (t_cu / 1e6)
            cand_map[vname] = {
                "us": t_cu,
                "gbps": bw_cu,
                "rel_l2_fp32": rel_l2,
                "cos_fp32": cos,
                "max_vs_triton": max_vs_tr,
            }
            if t_cu < best_us:
                best_us = t_cu
                best_vname = vname
                best_vid = vid

        # Verify CUDA Graph capture & replay on winning custom variant
        if has_masked:
            out_entries.zero_()
        ext.moe_wave_bf16_inplace(
            x, w13, w2, slots, weights,
            slot_cnt, slot_tok, slot_flat, inter_buf, out_entries, best_vid
        )
        ext.moe_combine_bf16_inplace(out_entries, out_cu, 1.0)
        cg_ref = out_cu.clone()

        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            ext.moe_wave_bf16_inplace(
                x, w13, w2, slots, weights,
                slot_cnt, slot_tok, slot_flat, inter_buf, out_entries, best_vid
            )
            ext.moe_combine_bf16_inplace(out_entries, out_cu, 1.0)
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            ext.moe_wave_bf16_inplace(
                x, w13, w2, slots, weights,
                slot_cnt, slot_tok, slot_flat, inter_buf, out_entries, best_vid
            )
            ext.moe_combine_bf16_inplace(out_entries, out_cu, 1.0)
        out_cu.zero_()
        g.replay()
        torch.cuda.synchronize()
        cg_ok = torch.equal(out_cu, cg_ref)

        bw_cu_best = (expert_bytes / 1e9) / (best_us / 1e6)
        gain_pct = (t_def - best_us) / t_def * 100.0
        tuned_str = f" | TrTuned={t_tuned:6.1f}us" if t_tuned is not None else ""
        print(
            f"{pname:13s} (T={T}, uniqE={distinct_slots:2d}, act={uniq_active:2d}) | "
            f"TrDef={t_def:6.1f}us ({bw_def:5.1f}GB/s){tuned_str} | "
            f"BestCU={best_vname:11s} {best_us:6.1f}us ({bw_cu_best:5.1f}GB/s) | "
            f"gain={gain_pct:+5.1f}% | cos={cand_map[best_vname]['cos_fp32']:.6f} | cg_ok={cg_ok}"
        )
        report["profiles"][pname] = {
            "T": T,
            "distinct_slots": distinct_slots,
            "active_entries": uniq_active,
            "triton_default_us": t_def,
            "triton_tuned_us": t_tuned,
            "best_cu_variant": best_vname,
            "best_cu_us": best_us,
            "gain_vs_default_pct": gain_pct,
            "cg_ok": cg_ok,
            "candidates": cand_map,
        }

    # Verify Hit-First split-wave in-place equivalence (hit_wave + miss_wave == single full wave!)
    print("\n=== Hit-First Split-Wave In-Place Equivalence Test ===")
    for T, n_full, n_hit in [(1, 8, 6), (4, 18, 15), (8, 26, 22)]:
        x = torch.randn(T, K, device="cuda", dtype=torch.bfloat16) * 0.5
        slots_full, weights = make_slots(T, topk, E, n_full, seed=777 + T)
        # Split slots_full into disjoint hit_slots and miss_slots by slot id threshold
        uniq = sorted(set(s for s in slots_full.cpu().flatten().tolist() if s >= 0))
        hit_set = set(uniq[:n_hit])
        slots_hit = torch.where(
            torch.tensor([[s in hit_set for s in row] for row in slots_full.cpu().tolist()], device="cuda"),
            slots_full,
            torch.full_like(slots_full, -1),
        )
        slots_miss = torch.where(slots_hit >= 0, torch.full_like(slots_full, -1), slots_full)

        inter_buf = torch.empty((T * topk, I), device="cuda", dtype=torch.bfloat16)
        ent_full = torch.empty((T, topk, K), device="cuda", dtype=torch.bfloat16)
        out_full = torch.empty((T, K), device="cuda", dtype=torch.bfloat16)
        ext.moe_wave_bf16_inplace(x, w13, w2, slots_full, weights, slot_cnt, slot_tok, slot_flat, inter_buf, ent_full, 1)
        ext.moe_combine_bf16_inplace(ent_full, out_full, 1.0)

        ent_split = torch.empty((T, topk, K), device="cuda", dtype=torch.bfloat16)
        out_split = torch.empty((T, K), device="cuda", dtype=torch.bfloat16)
        # Two waves write disjoint entries into ent_split directly -> NO torch.where needed!
        ext.moe_wave_bf16_inplace(x, w13, w2, slots_hit, weights, slot_cnt, slot_tok, slot_flat, inter_buf, ent_split, 1)
        ext.moe_wave_bf16_inplace(x, w13, w2, slots_miss, weights, slot_cnt, slot_tok, slot_flat, inter_buf, ent_split, 1)
        ext.moe_combine_bf16_inplace(ent_split, out_split, 1.0)

        exact_eq = torch.equal(out_full, out_split)
        max_diff = (out_full.float() - out_split.float()).abs().max().item()
        print(f"  T={T} (full={n_full}, hit={n_hit}, miss={n_full-n_hit}): bit_exact={exact_eq}, max_diff={max_diff:.4e}")
        assert exact_eq, f"Split-wave mismatch for T={T}!"

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"\nSaved P1 benchmark report to {args.out_json}")


if __name__ == "__main__":
    main()

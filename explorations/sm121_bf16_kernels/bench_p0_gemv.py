#!/usr/bin/env python3
"""P0 Microbenchmark: GB10 BF16 Dense Linear (QKV, O_proj, LM_Head, Router) for M in {1, 4, 8}.

Compares:
  1. Native torch.nn.functional.linear (cuBLAS baseline)
  2. Pad-to-4 cuBLAS trick (M=1 padded to [4, K] to force CUTLASS WMMA path)
  3. Custom CUDA C++ 128-bit streaming Warp-GEMV / Small-M variants (gemv_bf16_gb10.cu)
  4. CUDA Graph replay safety check + FP32 numerical & argmax audit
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

SHAPES = [
    ("QKV", 5120, 2048, 48),
    ("O_proj", 2048, 4096, 48),
    ("Router", 128, 2048, 48),
    ("LM_Head", 151936, 2048, 1),
]

M1_VARIANTS = {
    0: "cu_w4_r1_cs",
    1: "cu_w4_r2_cs",
    2: "cu_w4_r4_cs",
    3: "cu_w8_r1_cs",
    4: "cu_w8_r2_cs",
    5: "cu_w4_r2_nc",
    6: "cu_sn_w4_cs",
    7: "cu_sn_w8_cs",
}

SMALL_M_VARIANTS = {
    0: "cu_w4_r1_cs",
    1: "cu_w4_r2_cs",
    2: "cu_w8_r1_cs",
    3: "cu_w4_r1_nc",
    6: "cu_sn_w4_cs",
    7: "cu_sn_w8_cs",
}


class GemvExt:
    def __init__(self, so_path: str):
        self.lib = ctypes.CDLL(so_path)
        self.lib.gemv_bf16_launch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        self.lib.gemv_bf16_launch.restype = ctypes.c_int

    def gemv_bf16_variant(self, x: torch.Tensor, w: torch.Tensor, variant: int, out: torch.Tensor | None = None) -> torch.Tensor:
        M, K = x.shape
        N = w.shape[0]
        if out is None:
            out = torch.empty((M, N), device=x.device, dtype=x.dtype)
        stream = torch.cuda.current_stream().cuda_stream
        rc = self.lib.gemv_bf16_launch(
            ctypes.c_void_p(x.data_ptr()),
            ctypes.c_void_p(w.data_ptr()),
            ctypes.c_void_p(out.data_ptr()),
            int(M),
            int(N),
            int(K),
            int(variant),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"gemv_bf16_launch failed rc={rc}")
        return out


def build_extension(build_dir: str) -> GemvExt:
    src = str(Path(__file__).resolve().parent / "gemv_bf16_gb10.cu")
    os.makedirs(build_dir, exist_ok=True)
    so_path = os.path.join(build_dir, "libgemv_bf16_gb10.so")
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
            return GemvExt(so_path)
        last_err = res.stderr
    raise RuntimeError(f"nvcc compile failed:\n{last_err}")


def bench_fn(fn, warmup: int, iters: int, l2_flush: torch.Tensor | None = None) -> float:
    """Return median GPU execution time in microseconds using CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    times_us = []
    for _ in range(iters):
        if l2_flush is not None:
            l2_flush.zero_()
        st = torch.cuda.Event(enable_timing=True)
        ed = torch.cuda.Event(enable_timing=True)
        st.record()
        fn()
        ed.record()
        torch.cuda.synchronize()
        times_us.append(st.elapsed_time(ed) * 1000.0)
    times_us.sort()
    return times_us[len(times_us) // 2]


def check_accuracy(out: torch.Tensor, ref_cublas: torch.Tensor, ref_fp32: torch.Tensor) -> dict:
    o32 = out.float()
    c32 = ref_cublas.float()
    diff_c = (o32 - c32).abs()
    diff_f = (o32 - ref_fp32).abs()
    rel_l2 = (diff_f.pow(2).sum().sqrt() / (ref_fp32.pow(2).sum().sqrt() + 1e-12)).item()
    cos = F.cosine_similarity(o32.flatten(), ref_fp32.flatten(), dim=0).item()
    argmax_match = (out.argmax(dim=-1) == ref_cublas.argmax(dim=-1)).all().item()
    return {
        "max_abs_vs_cublas": float(diff_c.max().item()),
        "max_abs_vs_fp32": float(diff_f.max().item()),
        "rel_l2_vs_fp32": float(rel_l2),
        "cos_vs_fp32": float(cos),
        "argmax_eq_cublas": bool(argmax_match),
    }


def check_cuda_graph(ext, M: int, N: int, K: int, variant: int) -> bool:
    x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16)
    ref = ext.gemv_bf16_variant(x, w, variant)
    # Warmup on side stream before graph capture
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        _ = ext.gemv_bf16_variant(x, w, variant)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = ext.gemv_bf16_variant(x, w, variant)
    out.zero_()
    g.replay()
    torch.cuda.synchronize()
    return torch.equal(out, ref)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", default="/tmp/gemv_bf16_gb10_build")
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--no-flush", action="store_true", help="Disable L2 flush between iters")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    dev_name = torch.cuda.get_device_name(0)
    print(f"Device: {dev_name} | Torch: {torch.__version__} | CUDA: {torch.version.cuda}")
    t0 = time.time()
    ext = build_extension(args.build_dir)
    print(f"Extension compiled/loaded in {time.time() - t0:.2f}s")

    # 48 MB buffer to flush GB10's ~24 MB L2 cache between timing iterations (realistic cold-weight decode)
    l2_flush = None if args.no_flush else torch.empty(12 * 1024 * 1024, device="cuda", dtype=torch.int32)

    results = {"device": dev_name, "flush_l2": not args.no_flush, "cases": {}, "summary_per_fw_ms": {}}

    torch.manual_seed(20261230)
    for M in (1, 4, 8):
        print(f"\n==================== M = {M} ====================")
        variants = M1_VARIANTS if M == 1 else SMALL_M_VARIANTS
        base_fw_ms = 0.0
        best_fw_ms = 0.0
        results["cases"][str(M)] = {}

        for name, N, K, layers in SHAPES:
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.5
            w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * (K ** -0.5)
            bytes_rw = (N * K + M * K + M * N) * 2

            ref_cublas = F.linear(x, w)
            ref_fp32 = F.linear(x.float(), w.float())

            t_base = bench_fn(lambda: F.linear(x, w), args.warmup, args.iters, l2_flush)
            bw_base = (bytes_rw / 1e9) / (t_base / 1e6)

            cands = {"cublas": {"us": t_base, "gbps": bw_base}}

            # Optional pad-to-4 baseline for M=1
            if M == 1:
                x_pad = torch.zeros(4, K, device="cuda", dtype=torch.bfloat16)
                x_pad[0].copy_(x[0])
                t_pad = bench_fn(lambda: F.linear(x_pad, w)[:1], args.warmup, args.iters, l2_flush)
                bw_pad = (bytes_rw / 1e9) / (t_pad / 1e6)
                out_pad = F.linear(x_pad, w)[:1]
                cands["cublas_pad4"] = {
                    "us": t_pad,
                    "gbps": bw_pad,
                    "acc": check_accuracy(out_pad, ref_cublas, ref_fp32),
                }

            best_name = "cublas"
            best_us = t_base
            best_vid = -1

            for vid, vname in variants.items():
                # Skip small-N 1-CTA/row for LM Head (N=151936 would launch 151k blocks with 8 warps each)
                if vid in (6, 7) and N > 8192:
                    continue
                out_v = ext.gemv_bf16_variant(x, w, vid)
                acc = check_accuracy(out_v, ref_cublas, ref_fp32)
                t_v = bench_fn(
                    lambda vid=vid: ext.gemv_bf16_variant(x, w, vid),
                    args.warmup,
                    args.iters,
                    l2_flush,
                )
                bw_v = (bytes_rw / 1e9) / (t_v / 1e6)
                cands[vname] = {"us": t_v, "gbps": bw_v, "variant_id": vid, "acc": acc}
                if t_v < best_us:
                    best_us = t_v
                    best_name = vname
                    best_vid = vid

            # Graph capture verification for winning custom variant
            cg_ok = True
            if best_vid >= 0:
                cg_ok = check_cuda_graph(ext, M, N, K, best_vid)

            bw_best = (bytes_rw / 1e9) / (best_us / 1e6)
            save_fw_ms = (t_base - best_us) * layers / 1000.0
            base_fw_ms += t_base * layers / 1000.0
            best_fw_ms += best_us * layers / 1000.0

            print(
                f"  {name:8s} [{N:6d}x{K:4d}] x{layers:2d} | "
                f"cuBLAS={t_base:7.1f}us ({bw_base:5.1f} GB/s) -> "
                f"BEST={best_name:12s} {best_us:7.1f}us ({bw_best:5.1f} GB/s) | "
                f"save={save_fw_ms:+6.2f} ms/fw | cg_ok={cg_ok}"
            )
            if best_name != "cublas" and "acc" in cands[best_name]:
                a = cands[best_name]["acc"]
                print(
                    f"      acc: max_vs_cublas={a['max_abs_vs_cublas']:.4e} "
                    f"rel_l2={a['rel_l2_vs_fp32']:.4e} cos={a['cos_vs_fp32']:.6f} "
                    f"argmax_eq={a['argmax_eq_cublas']}"
                )

            results["cases"][str(M)][name] = {
                "shape": [M, N, K],
                "layers": layers,
                "best": best_name,
                "best_us": best_us,
                "base_us": t_base,
                "save_fw_ms": save_fw_ms,
                "cg_ok": cg_ok,
                "candidates": cands,
            }

        tot_save = base_fw_ms - best_fw_ms
        print(
            f"  >>> M={M} TOTAL Dense (critical path): "
            f"{base_fw_ms:.2f} ms/fw -> {best_fw_ms:.2f} ms/fw (NET SAVE = {tot_save:+.2f} ms/fw, "
            f"{tot_save / base_fw_ms * 100:+.1f}%)"
        )
        results["summary_per_fw_ms"][str(M)] = {
            "base_ms": base_fw_ms,
            "best_ms": best_fw_ms,
            "save_ms": tot_save,
        }

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved P0 benchmark report to {args.out_json}")


if __name__ == "__main__":
    main()

"""Runtime dispatcher for GB10 (SM121) BF16 Dense GEMV (P0) and 32-Slot Fused MoE (P1-B).

Controlled by independent environment flags:
  - SDAR_GB10_GEMV=1 : enable P0 custom BF16 linear kernels for M in {1, 4, 8}
  - SDAR_GB10_MOE=1  : enable P1-B custom 32-slot zero-redundancy Fused BF16 MoE kernels

Both paths are 100% static-grid, zero-dynamic-allocation (once workspace is initialized),
and verified CUDA Graph capture/replay safe.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional

import torch

GB10_GEMV_ENABLED = os.environ.get("SDAR_GB10_GEMV", "0") == "1"
GB10_MOE_ENABLED = os.environ.get("SDAR_GB10_MOE", "0") == "1"

_HERE = Path(__file__).resolve().parent
_GEMV_LIB = None
_MOE_LIB = None
_MOE_WS = None  # Shared static workspace across all 48 layers (serial execution, < 200 KB)

# Runtime counters for strict auditability
stats = {
    "gemv_calls": 0,
    "lm_head_calls": 0,
    "moe_waves": 0,
    "moe_combines": 0,
}
_LOGGED = set()


def _log_once(tag: str, msg: str) -> None:
    if tag not in _LOGGED:
        _LOGGED.add(tag)
        print(f"[GB10-OPS] {msg}", flush=True)


def reset_stats() -> None:
    for k in stats:
        stats[k] = 0


def _load_gemv_lib():
    global _GEMV_LIB
    if _GEMV_LIB is not None:
        return _GEMV_LIB
    so_path = os.environ.get("SDAR_GB10_GEMV_SO", str(_HERE / "libgemv_bf16_gb10.so"))
    if not os.path.isfile(so_path):
        raise FileNotFoundError(f"Missing GB10 GEMV library: {so_path}")
    lib = ctypes.CDLL(so_path)
    lib.gemv_bf16_launch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.gemv_bf16_launch.restype = ctypes.c_int
    _GEMV_LIB = lib
    return lib


def _load_moe_lib():
    global _MOE_LIB
    if _MOE_LIB is not None:
        return _MOE_LIB
    so_path = os.environ.get("SDAR_GB10_MOE_SO", str(_HERE / "libmoe_bf16_gb10.so"))
    if not os.path.isfile(so_path):
        raise FileNotFoundError(f"Missing GB10 MoE library: {so_path}")
    lib = ctypes.CDLL(so_path)
    lib.moe_wave_bf16_launch.argtypes = [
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
    lib.moe_wave_bf16_launch.restype = ctypes.c_int
    lib.moe_combine_bf16_launch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.moe_combine_bf16_launch.restype = ctypes.c_int
    _MOE_LIB = lib
    return lib


def get_moe_workspace(device: torch.device, max_slots: int = 32, max_tok: int = 8, topk: int = 8, inter_dim: int = 768):
    """Return shared static GPU workspace (< 200 KB) safe for CUDA Graph capture across all 48 layers."""
    global _MOE_WS
    if _MOE_WS is None or _MOE_WS[0].device != device:
        _MOE_WS = (
            torch.empty(max_slots, device=device, dtype=torch.int32),
            torch.empty((max_slots, max_tok), device=device, dtype=torch.int32),
            torch.empty((max_slots, max_tok), device=device, dtype=torch.int32),
            torch.empty((max_tok * topk, inter_dim), device=device, dtype=torch.bfloat16),
        )
    return _MOE_WS


def _select_gemv_variant(M: int, N: int, K: int) -> int:
    """Winning variant table from Spark 16 GB10 P0 microbenchmarks."""
    if M == 1:
        if N > 8192 or N <= 256:
            return 0  # cu_w4_r1_cs (LM_Head 237 GB/s, Router 9.9 us)
        return 7      # cu_sn_w8_cs (QKV 121.5 us, O_proj 98.0 us)
    elif M == 4:
        if N > 8192:
            return 2  # cu_w8_r1_cs (LM_Head 236 GB/s)
        return 7      # cu_sn_w8_cs (QKV 118.5 us, O_proj 105.2 us, Router 9.0 us)
    else:  # M == 8
        if N > 8192:
            return 0  # cu_w4_r1_cs (LM_Head 242 GB/s)
        if N <= 256:
            return 2  # cu_w8_r1_cs (Router 12.0 us)
        return 7      # cu_sn_w8_cs (QKV 120.5 us, O_proj 108.3 us)


def gb10_bf16_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    is_lm_head: bool = False,
) -> Optional[torch.Tensor]:
    """Run P0 GB10 BF16 linear if eligible; return None to fall back cleanly."""
    if not GB10_GEMV_ENABLED:
        return None
    if not (x.is_cuda and weight.is_cuda):
        return None
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    if not (x.is_contiguous() and weight.is_contiguous()):
        return None
    if weight.dim() != 2:
        return None

    orig_shape = x.shape
    if x.dim() == 2:
        x2d = x
    elif x.dim() == 3:
        x2d = x.view(-1, orig_shape[-1])
    else:
        return None

    M, K = x2d.shape
    N, K_w = weight.shape
    if M not in (1, 4, 8) or K != K_w or (K & 7) != 0:
        return None

    if out is not None:
        if not (out.is_cuda and out.dtype == torch.bfloat16 and out.is_contiguous() and out.shape == (M, N)):
            return None
        out2d = out
    else:
        out2d = torch.empty((M, N), device=x.device, dtype=torch.bfloat16)

    lib = _load_gemv_lib()
    vid = _select_gemv_variant(M, N, K)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    rc = lib.gemv_bf16_launch(
        ctypes.c_void_p(x2d.data_ptr()),
        ctypes.c_void_p(weight.data_ptr()),
        ctypes.c_void_p(out2d.data_ptr()),
        int(M),
        int(N),
        int(K),
        int(vid),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"gemv_bf16_launch failed rc={rc} for M={M},N={N},K={K},vid={vid}")

    if is_lm_head:
        stats["lm_head_calls"] += 1
        _log_once("lm_head", f"P0 LM_Head active (M={M}, N={N}, K={K}, vid={vid})")
    else:
        stats["gemv_calls"] += 1
        _log_once(f"gemv_{M}_{N}_{K}", f"P0 Dense Linear active (M={M}, N={N}, K={K}, vid={vid})")

    if x.dim() == 3 and out is None:
        return out2d.view(orig_shape[0], orig_shape[1], N)
    return out2d


def select_moe_variant(T: int, kind: str) -> int:
    """Winning variant table from Spark 16 GB10 P1-B microbenchmarks.
    kind in {'single', 'hot', 'cold'}:
      - 'cold' (miss_wave, 1-4 active slots): cu_w8_r1_cs (vid=3) wins +20.5% to +37.9%
      - 'hot' for T=1 (6 active slots): cu_w8_r1_cs (vid=3) wins +16.7%
      - 'single' / T>=4 'hot' (8-26 active slots): cu_w4_r1_cs (vid=0) wins +9.8% to +18.6%
    """
    if kind == "cold":
        return 3  # cu_w8_r1_cs
    if kind == "hot" and T == 1:
        return 3  # cu_w8_r1_cs
    return 0      # cu_w4_r1_cs


def gb10_moe_wave_inplace(
    hidden_states: torch.Tensor,  # [T, K] bf16
    w13: torch.Tensor,            # [32, 2*I, K] bf16
    w2: torch.Tensor,             # [32, K, I] bf16
    slots: torch.Tensor,          # [T, 8] int32 (-1 skipped)
    topk_weights: torch.Tensor,   # [T, 8] fp32
    out_entries: torch.Tensor,    # [T, 8, K] bf16 (written in-place for active entries only)
    kind: str = "single",
) -> None:
    T, K = hidden_states.shape
    E = w13.shape[0]
    I = w2.shape[2]
    topk = slots.shape[1]
    slot_cnt, slot_tok, slot_flat, inter_buf = get_moe_workspace(hidden_states.device, E, 8, topk, I)
    lib = _load_moe_lib()
    vid = select_moe_variant(T, kind)
    stream = torch.cuda.current_stream(hidden_states.device).cuda_stream
    rc = lib.moe_wave_bf16_launch(
        ctypes.c_void_p(hidden_states.data_ptr()),
        ctypes.c_void_p(w13.data_ptr()),
        ctypes.c_void_p(w2.data_ptr()),
        ctypes.c_void_p(slots.data_ptr()),
        ctypes.c_void_p(topk_weights.data_ptr()),
        ctypes.c_void_p(slot_cnt.data_ptr()),
        ctypes.c_void_p(slot_tok.data_ptr()),
        ctypes.c_void_p(slot_flat.data_ptr()),
        ctypes.c_void_p(inter_buf.data_ptr()),
        ctypes.c_void_p(out_entries.data_ptr()),
        int(T),
        int(K),
        int(E),
        int(I),
        int(topk),
        int(vid),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"moe_wave_bf16_launch failed rc={rc}")
    stats["moe_waves"] += 1
    _log_once(f"moe_{T}_{kind}", f"P1-B 32-Slot Fused MoE active (T={T}, kind={kind}, vid={vid})")


def gb10_moe_combine_inplace(
    out_entries: torch.Tensor,  # [T, 8, K] bf16
    out: torch.Tensor,          # [T, K] bf16
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    T, topk, K = out_entries.shape
    lib = _load_moe_lib()
    stream = torch.cuda.current_stream(out_entries.device).cuda_stream
    rc = lib.moe_combine_bf16_launch(
        ctypes.c_void_p(out_entries.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        int(T),
        int(topk),
        int(K),
        float(routed_scaling_factor),
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise RuntimeError(f"moe_combine_bf16_launch failed rc={rc}")
    stats["moe_combines"] += 1
    return out

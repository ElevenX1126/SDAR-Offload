#!/usr/bin/env python3
"""Patch an isolated SGLang overlay copy to integrate P0 (GB10 BF16 GEMV) + P1-B (32-Slot Fused MoE)
orthogonally on top of Breakable Decode Graph + Codex LocalMoE CUDA Graph.

Independent runtime env switches:
  SDAR_MOE_LOCAL=0|2|3   (Codex LocalMoE CUDA Graph)
  SDAR_GB10_GEMV=0|1     (P0 Dense Linear BF16 GEMV/Small-M)
  SDAR_GB10_MOE=0|1      (P1-B 32-Slot Fused CUDA MoE; captured inside LocalMoE when SDAR_MOE_LOCAL>=2)
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


NEW_LOCAL_MOE = '''"""32-slot BF16, one request. Graphs are per (executor, T), captured only at warmup.

Supports both original Triton fused_moe (SDAR_GB10_MOE=0) and P1-B 32-slot zero-redundancy
Fused BF16 CUDA MoE (SDAR_GB10_MOE=1), eliminating torch.where merge on cold waves.
"""
import torch

import gb10_bf16_ops as _gb10


class LocalMoE:
    def __init__(self, ex, layer, dispatch, t, max_mode):
        # All input addresses belong to this executor; no aliases to outer graph buffers.
        x = self.x = torch.empty_like(dispatch.hidden_states)
        self.outputs = {}
        self.graphs = {}
        self.owners = (
            layer.w13_weight,
            layer.w2_weight,
            ex._gpu_hit_ids,
            ex._gpu_hit_w,
            ex._gpu_miss_ids,
            ex._gpu_miss_w,
            ex._gpu_keep_hit,
            ex._gpu_slots,
        )
        self.slot_w = torch.empty_like(dispatch.topk_output.topk_weights)
        assert x.shape == (t, 2048) and x.dtype == torch.bfloat16 and self.slot_w.dtype == torch.float32
        assert layer.w13_weight.shape == (32, 1536, 2048) and layer.w2_weight.shape == (32, 2048, 768)
        assert dispatch.hidden_states_scale is None and dispatch.hidden_states_pre_quant is None
        assert ex.hit_first_mode == "overlap"
        self.use_gb10_moe = bool(_gb10.GB10_MOE_ENABLED)
        scale = float(ex.routed_scaling_factor if ex.routed_scaling_factor is not None else 1.0)

        if self.use_gb10_moe:
            # Ensure shared static workspace exists BEFORE CUDA Graph capture begins.
            _gb10.get_moe_workspace(x.device, 32, 8, 8, 768)
            self.hot_out = torch.empty((t, 8, 2048), device=x.device, dtype=torch.bfloat16)
            self.cold_final = torch.empty((t, 2048), device=x.device, dtype=torch.bfloat16)
            self.single_final = torch.empty((t, 2048), device=x.device, dtype=torch.bfloat16)

            def hit():
                _gb10.gb10_moe_wave_inplace(
                    x, layer.w13_weight, layer.w2_weight,
                    ex._gpu_hit_ids[:t], ex._gpu_hit_w[:t],
                    self.hot_out, kind="hot",
                )
                return self.hot_out

            def cold():
                # Disjoint write into self.hot_out -> eliminates torch.where completely!
                _gb10.gb10_moe_wave_inplace(
                    x, layer.w13_weight, layer.w2_weight,
                    ex._gpu_miss_ids[:t], ex._gpu_miss_w[:t],
                    self.hot_out, kind="cold",
                )
                return _gb10.gb10_moe_combine_inplace(self.hot_out, self.cold_final, scale)

            def single():
                _gb10.gb10_moe_wave_inplace(
                    x, layer.w13_weight, layer.w2_weight,
                    ex._gpu_slots[:t], self.slot_w,
                    self.hot_out, kind="single",
                )
                return _gb10.gb10_moe_combine_inplace(self.hot_out, self.single_final, scale)
        else:
            meta = dispatch.topk_output._replace(router_logits=None)

            def apply(ids, w):
                d = dispatch._replace(hidden_states=x, topk_output=meta._replace(topk_ids=ids, topk_weights=w))
                return ex.base_method.apply(layer=layer, dispatch_output=d).hidden_states

            def finish(y):
                return ex.contract.finish(merged=y, hidden_states=x, routed_scaling_factor=ex.routed_scaling_factor)

            def hit():
                return apply(ex._gpu_hit_ids[:t], ex._gpu_hit_w[:t])

            def cold():
                misses = apply(ex._gpu_miss_ids[:t], ex._gpu_miss_w[:t])
                torch.where(ex._gpu_keep_hit[:t], self.hot_out, misses, out=self.hot_out)
                return finish(self.hot_out)

            def single():
                return finish(apply(ex._gpu_slots[:t], self.slot_w))

        # Capture on a side stream before submitting any read for this layer.
        prev = torch.cuda.current_stream(x.device)
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(prev)
        with torch.cuda.stream(stream):
            x.zero_()
            self.slot_w.fill_(0.125)
            # Fill valid distinct slot ids [0..7] per token so warmup is representative & clean
            dummy_ids = torch.arange(8, device=x.device, dtype=torch.int32).unsqueeze(0).expand(t, 8)
            for ids, w in [
                (ex._gpu_hit_ids, ex._gpu_hit_w),
                (ex._gpu_miss_ids, ex._gpu_miss_w),
                (ex._gpu_slots, self.slot_w),
            ]:
                ids[:t].copy_(dummy_ids)
                w[:t].fill_(0.125)
            ex._gpu_keep_hit[:t].fill_(True)
            if not self.use_gb10_moe:
                self.hot_out = hit()
            else:
                hit()
            cold()
            single()
            stream.synchronize()

            def record(kind, fn):
                g = torch.cuda.CUDAGraph()
                g.capture_begin(capture_error_mode="thread_local")
                try:
                    y = fn()
                finally:
                    g.capture_end()
                self.graphs[kind] = g
                self.outputs[kind] = y
                return y

            if max_mode >= 3:
                out_hot = record("hot", hit)
                if not self.use_gb10_moe:
                    self.hot_out = out_hot
            record("cold", cold)
            if max_mode >= 2:
                record("single", single)
            stream.synchronize()
        prev.wait_stream(stream)

    def play(self, kind):
        self.graphs[kind].replay()
        return self.outputs[kind]
'''


def patch_file(path: Path, edits: list[tuple[str, str]]) -> None:
    assert not path.is_symlink(), f"Refusing to patch symlink: {path}"
    s = path.read_text()
    for old, new in edits:
        cnt = s.count(old)
        assert cnt == 1, f"{path}: expected 1 match, got {cnt} for:\n{old[:200]}"
        s = s.replace(old, new)
    compile(s, str(path), "exec")
    path.write_text(s)
    print(f"  [OK] patched {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overlay", required=True, help="Target isolated overlay root (contains sglang/)")
    ap.add_argument("--kernels-dir", required=True, help="Directory with gb10_bf16_ops.py and compiled .so files")
    ap.add_argument("--triton-json", default="", help="Optional tuned E=32,N=768,device_name=NVIDIA_GB10.json")
    args = ap.parse_args()

    ov = Path(args.overlay)
    kdir = Path(args.kernels_dir)
    pe = ov / "sglang/srt/layers/moe/paged_experts"
    assert pe.is_dir(), f"Missing {pe}"

    # 1. Install runtime module & precompiled CUDA libraries into overlay root (avoids circular imports!)
    for fname in ("gb10_bf16_ops.py", "libgemv_bf16_gb10.so", "libmoe_bf16_gb10.so"):
        src = kdir / fname
        assert src.is_file(), f"Missing {src}"
        shutil.copy2(src, ov / fname)
        print(f"  [OK] installed {ov / fname}")

    # Optional: install tuned Triton JSON for multi-wave / fallback
    if args.triton_json and Path(args.triton_json).is_file():
        cfg_dirs = list((ov / "sglang/srt/layers/moe").rglob("configs"))
        for cd in cfg_dirs:
            if cd.is_dir():
                shutil.copy2(args.triton_json, cd / Path(args.triton_json).name)
                print(f"  [OK] installed Triton config -> {cd / Path(args.triton_json).name}")
                break

    # 2. Upgrade local_moe.py to support P1-B inside LocalMoE CUDA Graph
    lm_path = pe / "local_moe.py"
    compile(NEW_LOCAL_MOE, str(lm_path), "exec")
    lm_path.write_text(NEW_LOCAL_MOE)
    print(f"  [OK] upgraded {lm_path}")

    # 3. Patch UnquantizedLinearMethod.apply for P0 (QKV, O_proj, Router)
    unquant_path = ov / "sglang/srt/layers/quantization/unquant.py"
    patch_file(
        unquant_path,
        [
            (
                "    def apply(\n"
                "        self,\n"
                "        layer: torch.nn.Module,\n"
                "        x: torch.Tensor,\n"
                "        bias: Optional[torch.Tensor] = None,\n"
                "    ) -> torch.Tensor:\n"
                "        if use_intel_amx_backend(layer):",
                "    def apply(\n"
                "        self,\n"
                "        layer: torch.nn.Module,\n"
                "        x: torch.Tensor,\n"
                "        bias: Optional[torch.Tensor] = None,\n"
                "    ) -> torch.Tensor:\n"
                "        if _GB10_OPS.GB10_GEMV_ENABLED and bias is None:\n"
                "            _gb10_out = _GB10_OPS.gb10_bf16_linear(x, layer.weight)\n"
                "            if _gb10_out is not None:\n"
                "                return _gb10_out\n"
                "        if use_intel_amx_backend(layer):",
            ),
            (
                "class UnquantizedLinearMethod(LinearMethodBase):",
                "import gb10_bf16_ops as _GB10_OPS\n\n\n"
                "class UnquantizedLinearMethod(LinearMethodBase):",
            ),
        ],
    )

    # 4. Patch LogitsProcessor._compute_lm_head for P0 (LM_Head)
    lp_path = ov / "sglang/srt/layers/logits_processor.py"
    patch_file(
        lp_path,
        [
            (
                "            if use_mm_out_dtype and (\n"
                "                self.use_fp32_lm_head or self.use_fp32_lm_head_output\n"
                "            ):",
                "            _gb10_lm_out = None\n"
                "            if (\n"
                "                _GB10_OPS.GB10_GEMV_ENABLED\n"
                "                and embedding_bias is None\n"
                "                and not self.use_fp32_lm_head\n"
                "                and not self.use_fp32_lm_head_output\n"
                "                and self.rl_on_policy_target is None\n"
                "            ):\n"
                "                _gb10_lm_out = _GB10_OPS.gb10_bf16_linear(\n"
                "                    hidden_states, lm_head.weight, out=out, is_lm_head=True\n"
                "                )\n"
                "            if _gb10_lm_out is not None:\n"
                "                logits = _gb10_lm_out\n"
                "            elif use_mm_out_dtype and (\n"
                "                self.use_fp32_lm_head or self.use_fp32_lm_head_output\n"
                "            ):",
            ),
            (
                "class LogitsProcessor(nn.Module):",
                "import gb10_bf16_ops as _GB10_OPS\n\n\n"
                "class LogitsProcessor(nn.Module):",
            ),
        ],
    )

    # 5. Patch executor.py so Eager MoE path (when SDAR_MOE_LOCAL=0 or 2) also supports P1-B cleanly
    ex_path = pe / "executor.py"
    patch_file(
        ex_path,
        [
            (
                "from sglang.srt.layers.moe.paged_experts import ssd_benchmark",
                "import gb10_bf16_ops as _GB10_OPS\nfrom sglang.srt.layers.moe.paged_experts import ssd_benchmark",
            ),
            (
                "                if local is not None and local_mode>=2 and not has_masked:\n"
                "                    local.x.copy_(dispatch_output.hidden_states)\n"
                "                    local.slot_w.copy_(dispatch_output.topk_output.topk_weights)\n"
                "                    if ssd_benchmark._batch_metrics is not None:\n"
                "                        ssd_benchmark._batch_metrics.local_single += 1\n"
                "                    return StandardCombineInput(hidden_states=local.play(\"single\"))\n"
                "                merged = run_on_slots(",
                "                if local is not None and local_mode>=2 and not has_masked:\n"
                "                    local.x.copy_(dispatch_output.hidden_states)\n"
                "                    local.slot_w.copy_(dispatch_output.topk_output.topk_weights)\n"
                "                    if ssd_benchmark._batch_metrics is not None:\n"
                "                        ssd_benchmark._batch_metrics.local_single += 1\n"
                "                    return StandardCombineInput(hidden_states=local.play(\"single\"))\n"
                "                if _GB10_OPS.GB10_MOE_ENABLED and not has_masked and T in (1, 4, 8) and K == 8 and dispatch_output.topk_output.topk_weights.dtype == torch.float32:\n"
                "                    _ent = torch.empty((T, K, dispatch_output.hidden_states.shape[-1]), device=dev, dtype=torch.bfloat16)\n"
                "                    _out = torch.empty_like(dispatch_output.hidden_states)\n"
                "                    _GB10_OPS.gb10_moe_wave_inplace(dispatch_output.hidden_states, layer.w13_weight, layer.w2_weight, slots, dispatch_output.topk_output.topk_weights, _ent, kind=\"single\")\n"
                "                    _scale = float(self.routed_scaling_factor if self.routed_scaling_factor is not None else 1.0)\n"
                "                    return StandardCombineInput(hidden_states=_GB10_OPS.gb10_moe_combine_inplace(_ent, _out, _scale))\n"
                "                merged = run_on_slots(",
            ),
            (
                "                else:\n"
                "                    merged = self.base_method.apply(\n"
                "                        layer=layer, dispatch_output=hit_dispatch\n"
                "                    ).hidden_states\n"
                "                    if local is not None:\n"
                "                        local.hot_out.copy_(merged)",
                "                else:\n"
                "                    if _GB10_OPS.GB10_MOE_ENABLED and T in (1, 4, 8) and K == 8 and hit_w.dtype == torch.float32:\n"
                "                        merged = local.hot_out if local is not None else torch.empty((T, K, dispatch_output.hidden_states.shape[-1]), device=dev, dtype=torch.bfloat16)\n"
                "                        _GB10_OPS.gb10_moe_wave_inplace(dispatch_output.hidden_states, layer.w13_weight, layer.w2_weight, hit_ids, hit_w, merged, kind=\"hot\")\n"
                "                    else:\n"
                "                        merged = self.base_method.apply(\n"
                "                            layer=layer, dispatch_output=hit_dispatch\n"
                "                        ).hidden_states\n"
                "                        if local is not None:\n"
                "                            local.hot_out.copy_(merged)",
            ),
            (
                "            if local is not None:\n"
                "                if ssd_benchmark._batch_metrics is not None:\n"
                "                    ssd_benchmark._batch_metrics.local_cold += 1\n"
                "                return StandardCombineInput(hidden_states=local.play(\"cold\"))\n"
                "            partial_miss = self.base_method.apply(",
                "            if local is not None:\n"
                "                if ssd_benchmark._batch_metrics is not None:\n"
                "                    ssd_benchmark._batch_metrics.local_cold += 1\n"
                "                return StandardCombineInput(hidden_states=local.play(\"cold\"))\n"
                "            if _GB10_OPS.GB10_MOE_ENABLED and T in (1, 4, 8) and K == 8 and miss_w.dtype == torch.float32:\n"
                "                _GB10_OPS.gb10_moe_wave_inplace(dispatch_output.hidden_states, layer.w13_weight, layer.w2_weight, miss_ids, miss_w, merged, kind=\"cold\")\n"
                "                _out = torch.empty_like(dispatch_output.hidden_states)\n"
                "                _scale = float(self.routed_scaling_factor if self.routed_scaling_factor is not None else 1.0)\n"
                "                return StandardCombineInput(hidden_states=_GB10_OPS.gb10_moe_combine_inplace(merged, _out, _scale))\n"
                "            partial_miss = self.base_method.apply(",
            ),
        ],
    )
    print("\n=== ALLIN OVERLAY PATCH COMPLETE ===")


if __name__ == "__main__":
    main()

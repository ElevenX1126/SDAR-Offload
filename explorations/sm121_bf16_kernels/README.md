# GB10 (SM121) BF16 算子优化套件（零冲突 / 零精损）

面向 NVIDIA GB10（273 GB/s LPDDR5X、48 SMs）上 Qwen3-30B-A3B（AR）与 SDAR-30B-A3B（`T=4/8`）BF16 + 32 槽卸载推理的底层计算算子优化，与 Breakable Graph / Local MoE CUDA Graph 完全正交叠加。

## 目录内容

- `gemv_bf16_gb10.cu` / `bench_p0_gemv.py` (**P0：Dense 线性层**)
  - 解决 cuBLAS `M=1` 走 `internal::gemvx::kernel` 仅打出 `161–187 GB/s`（60–68% 带宽）的退化问题；
  - 采用 128-bit `ld.global.cs.v4.u32` 流式加载（防 L2 污染）+ Shared Memory 激活缓存 + 严格 IEEE-754 FP32 累加，覆盖 `QKV [5120,2048]`、`O_proj [2048,4096]`、`LM_Head [151936,2048]`、`Router [128,2048]` 的 `M ∈ {1, 4, 8}`，零临时分配、原生兼容 CUDA Graph。
- `tune_p1_triton_moe.py` (**P1-A：Triton `fused_moe` GB10 BF16 专属调优**)
  - 补齐 SGLang 0.5.23 缺失的 `E=32,N=768,device_name=NVIDIA_GB10.json`，针对 AR/SDAR 全波与 Hit-First 拆波加权自动寻优，零代码侵入。
- `moe_bf16_gb10.cu` / `bench_p1_moe.py` (**P1-B：32-Slot 零冗余 Fused BF16 MoE**)
  - 按活跃槽位 `[0..31]` 分组读取权重（每个专家绝对只读 1 遍）、寄存器内融合 `Gate + Up + SiLU * Mul`（消除 `moe_align_block_size` padding 与 `intermediate_cache1` 往返）、空槽首指令瞬退（专治 Hit-First `miss_wave`）、Hit/Miss 直接原位写互斥条目消除 `torch.where`，全静态 Grid 兼容 CUDA Graph。
- `run_microbench.sh`：Spark 16 一键运行 P0 + P1-A + P1-B 独立微基准（约 3 分钟，不改动现有推理代码）。

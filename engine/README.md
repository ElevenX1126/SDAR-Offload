# `engine/` — 终版 Pure G3 推理引擎（SGLang 0.5.23 Overlay）

本目录收录最终验收的 **Pure G3** 推理引擎全部源码、相对官方 `sglang==0.5.23` 的统一补丁、零外部依赖 C 扩展、9 MiB 连续单块打包器与一键重建脚本。

在 **纯 BF16、每层 32 个 GPU 专家槽、纯 `O_DIRECT` 真实读盘、原生 cuBLAS/Triton 算子** 的约束下，Pure G3 与原始 v2（12/24）在 MT-Bench 80 题全量自然 EOS 测速中保持 **80/80 逐 token 输出与逐层专家换入 0-ULP 完全一致**，同时将 AR / SDAR 解码吞吐推升至 **6.578 / 10.285 tok/s（+56.4%）**。

---

## 目录结构

| 路径 | 职责说明 |
| --- | --- |
| [`apply_overlay.sh`](apply_overlay.sh) | 从官方 `sglang==0.5.23` 一键复现纯净 G3 overlay（基线哈希校验 → 应用补丁 → 复制运行时模块 → 编译 C 扩展 → 23 文件终版哈希校验） |
| [`patches/sglang-0.5.23-to-g3.patch`](patches/sglang-0.5.23-to-g3.patch) | 相对官方 SGLang 0.5.23 的 23 文件统一 diff 补丁 |
| [`patches/SHA256SUMS.official-0.5.23`](patches/SHA256SUMS.official-0.5.23) | 官方 SGLang 0.5.23 基线 21 个原文件（另新增 `dio.py` 与 `local_moe.py`）的 SHA-256 校验清单 |
| [`patches/SHA256SUMS.g3`](patches/SHA256SUMS.g3) | 终版 Pure G3 23 个 SGLang 核心文件的 SHA-256 校验清单 |
| [`overlay_files/sglang/`](overlay_files/sglang/) | 23 个已打补丁的完整源码副本，便于直接代码审计与查阅 |
| [`runtime_modules/bf16_uring_store.py`](runtime_modules/bf16_uring_store.py) | 9 MiB 连续单块专家存储、48 块 4 KiB 对齐锁页池、异步拷贝流与 `io_uring READ_FIXED` 封装 |
| [`runtime_modules/pager_timing.py`](runtime_modules/pager_timing.py) | 单进程/调度器内嵌的纯 G3 计时与 `io_uring` 读取器注入钩子 |
| [`csrc/_uring_reader_v3.c`](csrc/_uring_reader_v3.c) | 零依赖（仅 Linux 原生 `syscall(__NR_io_uring_*)`）固定缓冲池 `READ_FIXED` + 自适应分片 `io_uring` 读盘器 |
| [`csrc/_opt5a_route.c`](csrc/_opt5a_route.c) | 严格遵循 `-fno-fast-math -ffp-contract=off` 的 0-ULP CPU 路由与贪心缓存替换（含精确平局回退检测） |
| [`csrc/build_csrc.sh`](csrc/build_csrc.sh) | 编译 `_uring_reader_v3.so` 与 `_opt5a_route.so`（不依赖 `liburing-dev`） |
| [`tools/pack_bf16.py`](tools/pack_bf16.py) | 将 HuggingFace BF16 safetensors 专家权重离线重打包为 9 MiB 连续单块 `experts.bin`（含 4 KiB `O_DIRECT` 逐字节回读校验） |

---

## 核心改动分布（23 个 SGLang 文件）

1. **SDAR 块扩散与 KV Fusion 推理路径**（`sglang/srt/dllm/`、`models/sdar_moe.py`、`layers/attention/flashinfer_backend.py`、`managers/`）：
   - 实现 `block_size=4` 低置信度迭代去噪、Block Prefill、单步融合 Commit + 下一块 `[MASK]` 预测（`T=8`）与逐层 KV 回写；
   - 透传 `SDAR_DLLM_THRESHOLD`、`SDAR_BOUNDARY_SWAP_LAMBDA`（`T=8`）与 `SDAR_BOUNDARY_SWAP_LAMBDA_T4`（`T=4`）等环境变量。
2. **SSD 专家分页与 Phase-Aware 缓存近似路由**（`sglang/srt/layers/moe/paged_experts/`）：
   - `ssd_store.py` / `dio.py` / `bf16_uring_store.py`：每层 32 槽严格 LRU、`O_DIRECT` 零回退校验、9 MiB 连续布局与自适应分片 `io_uring`；
   - `executor.py` / `_opt5a_route.c`：阶段感知不对称贪心替换（`λ₈=0.007`、`λ₄=0.018`）、Hit-First 同层热冷波重叠（`SDAR_HIT_FIRST_MODE=overlap`）与 0-ULP 路由快速路径；
   - `local_moe.py` / `runners.py` / `method.py`：纯 BF16 局部 MoE CUDA Graph（`SDAR_MOE_LOCAL=3` 覆盖热波、冷波+合并、全命中单波）；
   - `ssd_benchmark.py`：逐前向与逐层细分计时（`wait / fill / submit / misc / wave / other`）及 `/sys/class/block/<dev>/stat` 真实物理读盘量核对。
3. **非 MoE 分段解码 CUDA Graph**（`model_executor/runner_backend/breakable_cuda_graph_backend.py`、`runner/decode_cuda_graph_runner.py`）：
   - 为 AR（`T=1`）与 SDAR 去噪步（`T=4`）启用跨 48 层动态专家卸载边界的 49 段 Breakable Decode CUDA Graph；SDAR 融合步（`T=8`）与多波回退路径自动安全走 Eager。

---

## 快速构建与校验

### 1. 校验本目录内 23 文件源码副本完整性

```bash
cd engine/overlay_files
shasum -a 256 -c ../patches/SHA256SUMS.g3
```

### 2. 从官方 `sglang==0.5.23` 重建运行态 Overlay（Linux 目标机）

```bash
# 假设官方 sglang 0.5.23 安装在 $VENV/lib/python3.12/site-packages/sglang
bash engine/apply_overlay.sh "$VENV/lib/python3.12/site-packages/sglang" "$SDAR_ROOT/overlay"
```

### 3. 打包 9 MiB 连续 BF16 专家权重

```bash
export MODEL_ROOT=/path/to/models
export SDAR_BF16_PACK_ROOT=/path/to/bf16-packs
python3 engine/tools/pack_bf16.py
```

执行后会在 `$SDAR_BF16_PACK_ROOT/<ModelName>/` 下生成 `experts.bin`（54 GiB，48 层 × 128 专家 × 9 MiB）与 `manifest.json`，并自动通过 `O_DIRECT` 抽检全部 48 层共 576 个投影矩阵的逐字节一致性。

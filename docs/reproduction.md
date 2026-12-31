# 端到端复现指南（Reproduction Guide）

本文档说明如何在 **端侧单卡环境（NVIDIA DGX Spark / GB10 或同类 Linux + NVMe SSD 平台）** 复现 Pure G3 速度评测，以及在 **NVIDIA A100 节点** 复现六大基准 16,823 题精度评测。

---

## 一、模型与软件依赖

### 1. 开源模型权重（需用户自行下载）

本仓库不包含任何模型权重文件，请在本地或 HuggingFace / ModelScope 下载以下两套原生 BF16 权重至 `$MODEL_ROOT`：

| 模型 | 角色 | 规模 | 专家权重总量 |
| --- | --- | --- | ---: |
| `Qwen3-30B-A3B-Instruct-2507` | 自回归（AR）同底座基线 | 48 层 × 128 专家（Top-8） | 54 GiB |
| `SDAR-30B-A3B-Chat` | 块扩散（Block Diffusion, `B=4`）主模型 | 48 层 × 128 专家（Top-8） | 54 GiB |

### 2. 核心软件栈

- **推理底座**：官方 `sglang==0.5.23`（Python 3.12、PyTorch 2.x、CUDA 12.8+ / 13.0、Triton 3.8+）
- **Linux 内核要求（Spark 速度端）**：支持 `O_DIRECT` 与 `io_uring`（内核 ≥ 5.10，推荐 ≥ 6.8），并具备 `gcc`（仅需标准 libc 头文件，**不依赖 `liburing-dev`**）
- **精度评测框架（A100 端）**：OpenCompass + 本仓库 [`eval/accuracy_a100/`](../eval/accuracy_a100/README.md) 中的 `PinnedExpertStore` 与 15 文件 overlay

---

## 二、Spark GB10 速度评测复现（Pure G3，纯 BF16，32 槽 `O_DIRECT`）

### 步骤 1：配置环境变量

```bash
cp .env.example .env
# 编辑 .env，设置本机的 SDAR_ROOT、MODEL_ROOT、SDAR_BF16_PACK_ROOT 与 NVMe 设备统计路径
source .env
```

### 步骤 2：构建纯净 Pure G3 Overlay 并编译 C 扩展

```bash
# 查询官方 sglang 0.5.23 安装路径
SGLANG_PKG=$(python3 -c 'import pathlib, sglang; print(pathlib.Path(sglang.__file__).parent)')

# 一键重建纯净 overlay（含官方基线 SHA256 校验、打补丁、编译 _uring_reader_v3.so 与 _opt5a_route.so、终版 23 文件校验）
bash engine/apply_overlay.sh "$SGLANG_PKG" "$SDAR_ROOT/overlay"
```

### 步骤 3：离线重打包 9 MiB 连续单块专家权重

```bash
python3 engine/tools/pack_bf16.py
```

- 读取 `$MODEL_ROOT/Qwen3-30B-A3B-Instruct-2507` 与 `$MODEL_ROOT/SDAR-30B-A3B-Chat`；
- 输出到 `$SDAR_BF16_PACK_ROOT/<ModelName>/experts.bin`（每模型 54 GiB，严格按 `(layer * 128 + expert) * 9 MiB` 4 KiB 对齐）及 `manifest.json`；
- 原始 safetensors 保持只读，模型启动时仍由原始目录加载非专家权重与 tokenizer。

### 步骤 4：运行单测（`O_DIRECT` 对齐与分页行为校验）

```bash
PYTHONPATH="$SDAR_ROOT/overlay:eval/speed_spark:eval/speed_spark/common" \
    python3 -m unittest discover -s eval/speed_spark/tests
```

### 步骤 5：运行完整 MT-Bench 80 题自然 EOS 同机成对测速

Pure G3 终版核心环境变量（完整见 `.env.example` 与 [`eval/speed_spark/launch_g3_80.sh`](../eval/speed_spark/launch_g3_80.sh)）：

| 环境变量 | Pure G3 终版取值 | 说明 |
| --- | --- | --- |
| `SGLANG_SSD_EXPERT_OFFLOAD` | `1` | 启用每层 32 槽 SSD 专家卸载 |
| `SDAR_SSD_O_DIRECT` | `1` | 强制 `O_DIRECT`（零 Page Cache 回退） |
| `SGLANG_EXPERT_READ_DEPTH` | `4` | 专家并发读盘上限 |
| `SDAR_URING_SQPOLL_MS` | `0` | 关闭 SQPOLL，纯同步 `io_uring_enter` 提交与收割 |
| `SDAR_URING_SPLIT_MODE` | `adaptive` | 缺失 1/2/≥3 专家时动态 4/2/1 分片 `READ_FIXED` |
| `SDAR_HIT_FIRST_MODE` | `overlap` | 同层 Hit-First 热波计算与缺失专家读盘重叠 |
| `SDAR_DECODE_CUDA_GRAPH` | `breakable` | AR（`T=1`）与 SDAR（`T=4`）49 段非 MoE 分段图 |
| `SDAR_MOE_LOCAL` | `3` | Pure G3：热波 + 冷波与合并 + 全命中单波局部图（原生 BF16 算子） |
| `SDAR_DLLM_THRESHOLD` | `0.85` | SDAR 置信度提交阈值 |
| `SDAR_BOUNDARY_SWAP_LAMBDA` | `0.007` | Phase-Aware 融合提交步（`T=8`）缓存替换代价 |
| `SDAR_BOUNDARY_SWAP_LAMBDA_T4` | `0.018` | Phase-Aware 去噪步（`T=4`）缓存替换代价 |

准备入口目录并将 `eval/speed_spark/manifests/{ids.txt,manifest_256.json,reference_256.json}` 放入目标运行目录后执行：

```bash
bash eval/speed_spark/launch_g3_80.sh
```

验收检查项（对应 [`results/speed_mtbench80/REPORT_80.txt`](../results/speed_mtbench80/REPORT_80.txt)）：
- `buf=0`、`dev/app ≈ 1.0000`（无静默缓冲读回退，物理读盘与逻辑换入字节一致）；
- `max_init_res ≈ 0.0`（请求级冷启动隔离）；
- `output_ids=80/80`、`step_loads=80/80`（与无系统优化的 v2 基线 0-ULP 逐 token 一致）。

---

## 三、A100 六项全量精度评测复现（16,823 题）

由于 SSD 卸载只改变专家换入延迟而不改变数值结果，在 A100 多卡节点上我们采用主机锁页内存 `PinnedExpertStore`（严格仿真每层 32 槽 LRU 与相同 Phase-Aware 路由规则），加速六大基准 16,823 题全量评测（MMLU、GSM8K、Math500、HumanEval、MBPP、IFEval）。

1. 从官方 `sglang==0.5.23` 应用 [`eval/accuracy_a100/overlay/sglang-0.5.23-to-a100-phase-aware.patch`](../eval/accuracy_a100/overlay/sglang-0.5.23-to-a100-phase-aware.patch)，并用 `eval/accuracy_a100/overlay/SHA256SUMS` 校验全部 15 个文件；
2. 设置 `A100_ROOT` 与 `MODEL_ROOT`；
3. 按需运行 [`eval/accuracy_a100/scripts/launch_code2.sh`](../eval/accuracy_a100/scripts/launch_code2.sh)、[`launch_3bench.sh`](../eval/accuracy_a100/scripts/launch_3bench.sh) 与 [`launch_mmlu.sh`](../eval/accuracy_a100/scripts/launch_mmlu.sh)，详见 [`eval/accuracy_a100/README.md`](../eval/accuracy_a100/README.md)。

---

## 四、无需 GPU 的离线分析与时间线复算

本仓库已归档脱敏后的 Nsight 采样数据与结果表，在任意普通 CPU 机器上即可秒级复算：

```bash
# 复算 Pure G3 Nsight 硬件时间线并集与空档分解表
cd analysis/timeline_g3
python3 -B analyze.py
python3 -B review.py
```

执行后会无差异重建 `analysis/timeline_g3/summary.csv` 与 `analysis/timeline_g3/comparisons.csv`，并可在浏览器中直接打开 `analysis/timeline_g3/index.html` 查看交互式可视化摘要。

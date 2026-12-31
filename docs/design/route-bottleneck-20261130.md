# SDAR SSD 专家卸载项目：背景、路线与当前状态

> 状态截至 2026-11-30 10:35（Asia/Shanghai）。  
> 本文面向首次接触本项目的讨论者，只陈述项目目标、技术背景、实验口径、已确认结果和当前状态，不包含优化建议或效果预测。

## 项目摘要

- 本项目把 SDAR-30B-A3B MoE 的专家权重放到 SSD，研究块扩散解码减少目标模型前向后，能否在专家需要按需换入 GPU 的条件下获得实际加速。
- 当前实验已经证明动态 SDAR 能明显减少前向：b4 0.80 相比 b4 static，13 题汇总前向数从 1,486 降至 628，TPF 从 0.98 提高到 2.29。
- 当前主要系统开销不是前向次数本身，而是专家换入。b4 0.80 的 13 题 decode trace 中，expert page-in 为 179.775 s，占 decode 时间的 76.6%。
- 当前 SDAR 主路线已从 b8 切换为 b4；主要外部基线已从 EAGLE-3 改为 Qwen3-30B-A3B-Instruct-2507 纯 AR；DCD 暂时废弃。
- 已完成 b4/b8 的 static、0.90、0.80 mini-bench。正在进行 EAGLE-3 重跑及其后的 AR 基线；A100 上已提交 b4 static 六项质量评测；clean b4 的逐 expert ID 访问 trace 尚未生成。

## 1. 项目在研究什么

本项目研究的是：**在单卡 NVIDIA GB10 Spark 上，将 30B-A3B MoE 模型的大部分专家权重放在 SSD，仅按需换入 GPU 时，SDAR 的块扩散解码能否把“更少的模型前向”转化为实际的端到端速度收益。**

研究对象是 `SDAR-30B-A3B-Chat`。它基于 Qwen3-30B-A3B 的 MoE 结构，共 48 层，每层 128 个专家，每个 token 在每层选择 8 个专家。完整权重约 61 GB。

上游 SDAR 的核心思想是把自回归和离散扩散结合起来：

- 普通自回归（AR）每次目标模型前向生成 1 个 token。
- SDAR 一次处理一个 token block，在同一个 block 内通过多轮去噪逐步解除 mask。
- 动态 SDAR 可以在一次前向中同时确认多个高置信 token，因此能够用更少的前向完成同样长度的生成。

本项目与普通全权重驻留推理的区别在于：**一次前向的成本不仅取决于计算，还取决于该前向触发了多少非驻留专家，以及这些专家从 SSD/主存换入 GPU 的耗时。** SDAR 同时处理多个位置时，每层涉及的专家集合通常大于单 token AR。由此形成项目当前测量的两个量：

1. SDAR 每次前向能提交多少输出 token，即 TPF（tokens per forward）。
2. 为完成这些前向，需要换入多少专家，以及 page-in 在总耗时中占多少。

因此，本项目不是只比较模型理论前向数，也不是直接复用 SDAR 上游的全驻留吞吐结论，而是在 SSD 专家卸载条件下同时记录模型前向、专家访问、数据搬运和端到端时间。

## 2. 当前系统是怎样运行的

当前 Spark 实验系统基于 SGLang 0.5.23 的 Paged Experts eager 路径：

- 非驻留专家权重按需从文件后端加载。
- 每层独立维护 GPU 专家槽。
- 当前 mini-bench 使用每层 64 个 resident expert slots。
- 每个请求开始前重置 GPU 专家 residency。
- 文件页缓存按 cold 条件处理。
- batch size 为 1，BF16，关闭 CUDA graph，关闭 radix cache，greedy decoding，自然 EOS，最多生成 4096 token。
- 当前 SDAR b4 实验走 clean KV-fusion 路径，配置为 `sdar_fused_commit=true` 和 `sdar_block_prefill=true`。

主要硬件与运行位置：

| 环境 | 用途 | 说明 |
| --- | --- | --- |
| Spark 11 机 | 速度实验与专家访问 trace | NVIDIA GB10 单卡；当前完整保存 b8，b4 权重尚缺两个分片 |
| Spark 12 机 | 已完成的 SDAR b4/b8 mini-bench、当前基线重跑 | NVIDIA GB10 单卡；b4 模型完整 |
| A100 DLC | 六项大规模质量评测 | 当前已提交 b4 static 任务 |

## 3. SDAR 配置中的 b4、b8、static 和动态阈值

### b4 与 b8

- **b4**：模型按 block size 4 训练/微调，对应 `SDAR-30B-A3B-Chat`。
- **b8**：模型按 block size 8 训练/微调，对应 `SDAR-30B-A3B-Chat-b8`。
- b4 与 b8 是不同 checkpoint，不是只修改一个推理参数。
- block 越大，一次前向能够同时覆盖的 token 位置越多；同时，一次前向中出现的专家并集也会变化。

### Static 与动态阈值

- **static**：阈值为 1.0，按固定去噪进度解除 mask。
- **动态 0.90 / 0.80**：根据 token 置信度提前解除多个 mask。数值越低，置信度门槛越低。
- 动态解码直接改变两个量：完成生成所需的前向数，以及每次前向同时处理的位置数。

### 当前使用的指标

| 指标 | 含义 |
| --- | --- |
| prefill 时间 | 处理输入 prompt 并建立初始状态的时间 |
| decode 时间 | 生成输出 token 的时间 |
| wall 时间 | 单次请求从开始到结束的端到端时间 |
| decode tok/s | 输出 token 数除以 decode 时间 |
| 前向数 | decode 阶段调用目标模型的次数 |
| TPF | 输出 token 数 / decode 前向数 |
| 专家换入数 | 非驻留专家被装入 GPU slot 的次数 |
| 换入/token | 每生成一个输出 token 发生的专家换入数 |
| 换入/前向 | 每次目标模型前向发生的专家换入数 |

TPF 是算法并行度指标，不等同于端到端吞吐。端到端速度还包含专家 page-in、wave execution、prefill 和其他运行开销。

## 4. 项目路线的演变

### 4.1 SSD 专家卸载接入

项目首先在 Spark 上跑通了 Qwen3 AR、Qwen3 + EAGLE-3 和 SDAR 的统一 SSD 专家卸载路径，并验证了短请求输出与各自全驻留路径的逐 token 一致性。

早期每层 8、24、32 个专家槽扫描显示：槽位从 8 增至 32 后，SDAR 每层平均执行 wave 数从 2.83 降至 1，单请求 decode 专家换入从 11,582 次降至 3,411 次。该阶段使用 3 条固定英文短请求和 SDAR 动态阈值 0.90。

随后在 64 槽条件下统一比较 Qwen3 AR、EAGLE-3 和 SDAR，并扩展为当前 14 题、每题 3 次 cold repeat 的 mini-bench。

### 4.2 b8 阶段

项目先测试了 b8 static、0.90 和 0.80。动态阈值提高了 TPF、减少了前向数，但 SSD 专家换入仍然占据较大开销。14 题中 `math_prm800k_500/168` 在 b8 0.90 和 0.80 结果里跑飞，显著拉高了总输出 token 和汇总速度，因此该题后来从所有配置中统一删除，形成 13 题可比表。

### 4.3 当前 b4 路线

当前 SDAR 主体由 b8 切换为 b4。现有 b4 static、0.90、0.80 已完成同一 mini-bench。过滤后的 13 题中，三组 b4 均为 12/13 正确；三组 b8 均为 11/13 正确。

当前主要外部基线改为 **Qwen3-30B-A3B-Instruct-2507 自回归解码**。EAGLE-3 结果继续作为投机解码对照，b4 static 作为 SDAR 内部静态对照。

DCD 路线已经暂时废弃，后续实验不使用 DCD。2026-11-27 已完成的 b4 static、0.90、0.80 也没有使用 DCD；它们虽然归档在名称含 `sdar-dcd` 的历史目录中，实际执行的是 clean KV-fusion overlay。

## 5. 当前核心 mini-bench 结果

当前 mini-bench 包含 14 题，每题 3 次 cold repeat。下表统一删除 `math_prm800k_500/168`，汇总其余 13 题。

| 指标 | Qwen+EAGLE-3 | b8 static | b8 0.90 | b8 0.80 | b4 static | b4 0.90 | b4 0.80 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| prefill 耗时 (s) | 474.9 | 446.4 | 434.7 | 466.3 | 432.9 | 467.9 | 437.7 |
| decode 耗时 (s) | 274.9 | 388.7 | 230.8 | 222.5 | 385.7 | 247.9 | 234.5 |
| 端到端 wall (s) | 750.9 | 833.0 | 662.4 | 690.4 | 817.7 | 714.9 | 667.6 |
| decode 吞吐 (tok/s) | 12.33 | 3.59 | 6.07 | 6.30 | 3.79 | 5.89 | 6.14 |
| 输出 token 数 | 3,389 | 1,395 | 1,402 | 1,402 | 1,461 | 1,461 | 1,440 |
| decode 前向数 | 1,273 | 1,446 | 513 | 444 | 1,486 | 689 | 628 |
| TPF | 2.66 | 0.96 | 2.73 | 3.16 | 0.98 | 2.12 | 2.29 |
| decode 专家换入 | 96,493 | 172,051 | 112,031 | 106,076 | 191,310 | 122,892 | 118,079 |
| 换入/token | 28.5 | 123.3 | 79.9 | 75.7 | 130.9 | 84.1 | 82.0 |
| 换入/前向 | 75.8 | 119.0 | 218.4 | 238.9 | 128.7 | 178.4 | 188.0 |

正确性结果：

| 配置 | 正确题数 | 错题 |
| --- | ---: | --- |
| Qwen+EAGLE-3 | 13/13 | 无 |
| b8 static / 0.90 / 0.80 | 11/13 | `HumanEval/128`、`IFEval/122` |
| b4 static / 0.90 / 0.80 | 12/13 | `HumanEval/128` |

该表已经确认的直接关系包括：

- b4 从 static 切换到 0.80 后，decode 前向数从 1,486 降至 628，TPF 从 0.98 增至 2.29，decode 时间从 385.7 s 降至 234.5 s。
- b4 0.80 每次前向的专家换入数为 188.0，高于 b4 static 的 128.7；由于前向总数减少，换入/token 从 130.9 降至 82.0。
- b8 0.80 的 TPF 为 3.16，b4 0.80 为 2.29；b8 0.80 的 decode 时间为 222.5 s，b4 0.80 为 234.5 s。
- 过滤后 b4 三组正确性为 12/13，b8 三组为 11/13。
- EAGLE-3 输出 3,389 token，SDAR 各组输出约 1,400 token；总 wall 和总 decode 时间包含输出长度差异。
- 表中的 EAGLE-3 历史结果来自 11 机，SDAR 历史结果来自 12 机。

当前聚合口径为：prefill/decode 对每题的 3 次 trace phase time 取平均后求和；wall、token、前向和专家换入对每题的 3 次重复取中位数后求和。因此该表同时包含逐题 mean 和逐题 median 两种聚合方式。

## 6. 当前已定位到的 b4 卸载开销

对 b4 0.80 的 13 题逐题中位数 trace 汇总如下。该汇总口径与上一节表格的 phase time 口径不同。

### Prefill

- trace prefill：431.909 s。
- expert page-in：429.453 s，占 trace prefill 的 99.4%。
- 专家换入：58,090 次。
- device/process read：551.48 GB。
- 当前 cold/request-reset 配置下没有 GPU expert cache hit。

### Decode

- trace decode：234.725 s。
- expert page-in：179.775 s，占 trace decode 的 76.6%。
- wave execution：41.856 s，占 trace decode 的 17.8%。
- 专家请求：824,250 次。
- 专家换入：118,079 次。
- 请求 miss rate：14.33%。
- 输出 token：1,440；decode 前向：628。
- 平均每个输出 token 产生约 572.4 次专家请求和 82.0 次专家换入。
- 平均每层每前向产生约 27.4 个 distinct expert requests 和 3.92 个 expert misses。

在当前已拆分的 b4 0.80 decode 时间中，page-in 是最大组成部分；wave execution 是第二大已记录组成部分。

## 7. 当前证据还缺什么

现有 b4 `steps.jsonl` 记录的是逐前向聚合量，包括 expert requests、expert loads、layers、waves、multiwave layers、page-in time、wave time、read bytes、remaining masks 和 fused pairs。

2026-11-27 的 b4 实验没有开启详细 route logging，因此现有结果不包含：

- 每个 token、每层实际选中的 expert ID。
- 专家访问的时间顺序。
- 每次访问前后的 residency 变化。
- 哪些专家在相邻去噪轮次或相邻前向中重复出现。

历史代码中的详细 route logger 位于 DCD 分支，不属于当前 clean KV-fusion 路径，也没有用于现有 b4 结果。当前尚未生成 clean b4 的详细专家访问 trace。

## 8. 当前正在进行的实验

### Spark 速度基线

12 机正在重跑 14 题、每题 3 次 cold repeat 的 EAGLE-3 `redhat-3`。该任务于 2026-11-30 10:08:31 启动。

同一运行目录已经设置链式 AR 任务：`redhat-3` 结束后，运行 `Qwen3-30B-A3B-Instruct-2507` 的纯 AR 基线。该 AR 配置不使用 draft model，其他主要卸载和生成设置与当前 mini-bench 对齐。截至本文快照时间，AR 尚未启动。

因此，第 5 节的现有核心表还没有当前主基线——Qwen3 Instruct AR——的新结果。

### A100 质量评测

已提交 b4 static 的六项完整质量评测：

- DLC job ID：`dlc6kb0nfb2n1lx5`。
- 资源：4 × A100、20 CPUs、400 GiB memory、128 GiB shared memory。
- 模型：`JetLM/SDAR-30B-A3B-Chat@f5add2a159163a2a8f07e9da7dfcbfaadc73d6d4`。
- 配置：static b4、BF16、eager、greedy、自然 EOS。
- 数据：HumanEval、MBPP、GSM8K、Math500、IFEval、MMLU，共 16,823 prompts；不含 MathBench。
- 本地最后记录状态：`EnvPreparing`。

当前本地证据中没有 b4 0.80 六项完整质量任务的提交记录。

### b4 专家访问 trace

计划使用 11 机生成 clean b4 详细专家访问 trace。11 机当前 b4 模型权重 49 个分片中有 47 个完整，缺少两个完整分片：

- `layer-30-ep-0-of-1.safetensors`
- `layer-44-ep-0-of-1.safetensors`

两个完整分片各为 1,246,289,400 bytes。已有断点文件分别为 563,984,548 bytes 和 514,728,311 bytes；另有一次中止传输留下的 61,102,080-byte layer-30 目标文件。

已测试的 12→11 `scp` 速度约 0.35 MiB/s；`huggingface.co` 小文件请求在 30 秒内没有返回；`hf-mirror.com` 的 1 MiB range 请求约 145 KiB/s。当前 11 机没有 b4 下载任务在后台运行，GPU 正由非本项目的 Qwen3.6/DFlash 实验占用。

## 9. 当前项目状态概览

| 项目组成 | 当前状态 |
| --- | --- |
| SGLang SSD 专家卸载路径 | 已跑通 Qwen3 AR、EAGLE-3 和 SDAR |
| b8 static/0.90/0.80 mini-bench | 已完成；统一过滤跑飞题后形成 13 题结果 |
| b4 static/0.90/0.80 mini-bench | 已完成；clean KV-fusion、无 DCD |
| 主速度基线 | 已确定为 Qwen3-30B-A3B-Instruct-2507 AR；新一轮结果尚未产生 |
| EAGLE-3 对照 | 旧结果已存在；12 机正在重跑 |
| b4 static 六项完整质量评测 | A100 DLC 已提交，最后记录为 `EnvPreparing` |
| b4 0.80 六项完整质量评测 | 当前本地证据中无提交记录 |
| b4 聚合卸载 trace | 已有，可拆分 page-in、wave 和换入统计 |
| b4 逐 expert ID 访问 trace | 尚未生成 |
| DCD | 暂时废弃；后续实验不使用 |

## 10. 证据位置

- b4 mini-bench 结果：`artifacts/execution/20261127/sdar-dcd/b4/`
- b4 执行脚本：`artifacts/execution/20261127/sdar-dcd/execute_b4.sh`
- b4 benchmark：`artifacts/execution/20261127/sdar-dcd/benchmark_b4.py`
- 历史 DCD route logger：`artifacts/execution/20261127/sdar-dcd/ssd_benchmark.py`
- A100 b4 static 记录：`artifacts/execution/20261130/sglang-sdar-b4-static-six-dlc/`
- 项目早期卸载阶段记录：`sdar转接卸载对齐.md`
- SDAR 上游说明：`artifacts/sources/SDAR-README.md`


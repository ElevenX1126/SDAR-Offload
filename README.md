# SDAR-Offload: Edge SSD Expert Offloading & Phase-Aware Approximate Routing

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/SGLang-0.5.23-green.svg)](engine/README.md)
[![Precision](https://img.shields.io/badge/Precision-Pure_BF16_0--ULP-orange.svg)](docs/report/SDAR-Offload-Full-Report.md)

**在端侧单卡统一内存平台（NVIDIA DGX Spark / GB10，单盘 NVMe SSD）上，基于 SGLang 0.5.23 实现 30B-A3B 块扩散 MoE 模型（`SDAR-30B-A3B-Chat`）的 SSD 专家卸载与阶段感知缓存近似路由（Phase-Aware λ）。**

在严守 **纯 BF16、每层 32 个 GPU 专家槽（显存压缩 ~70%）、纯 `O_DIRECT` 真实读盘、0-ULP 逐 token 等价** 的约束下，相比同底座自回归基线（`Qwen3-30B-A3B-Instruct-2507`）实现 **+56.4% 解码加速**（`6.58 → 10.29 tok/s`），同时在 A100 六大基准 16,823 题全量评测中相对官方静态基线精度仅变化 **−0.42%**（远优于 1% 红线）。

---

## 核心研究发现

1. **SSD 卸载下，“更少前向”不等于更快**：SDAR 一次块前向需服务多个位置，每层活跃专家并集约为单 token AR 的 3.56 倍，单步换入高达 AR 的 8–9 倍，完全抵消 TPF 优势；离线回放证明即便做到离线最优缓存淘汰（Belady），SDAR 仍慢于 AR，必须从路由侧减少换入需求。
2. **统一 $\lambda$ 存在 1.81× 宽度偏差与 2.36× 误差倒挂**：启用 KV Fusion 后，融合提交前向（`T=8`）的分母原生概率总和约为后续去噪前向（`T=4`）的 1.81 倍，导致统一 $\lambda$ 暗中对最关键的 `T=8` 施加更高绝对门槛，使全 `[MASK]` 定调的首轮去噪承受了 2.36 倍于后续去噪的路由损失（4.60% vs 1.95%）。
3. **Phase-Aware $\lambda$ 精准破局**：采用零额外显存的非对称阶段定价 $(\lambda_8, \lambda_4) = (0.007, 0.018)$（扣除 1.81× 宽度归一化纠偏后，实际阶段保护余量仅 +42%），将 `T=8` Commit 与首轮去噪路由损失分别压降 29.6% 与 27.3%，同时减少平均仅剩 1.87/4 待定位置的 `T=4` 冗余换入。
4. **强共同底座加固与硬件极限验证（Pure G3）**：在不改变权重精度、32 槽容量与原生算子（80/80 0-ULP 一致）的前提下，叠加 9 MiB 连续单块、`io_uring READ_FIXED` 异步直读、0-ULP C 路由、同层 Hit-First 重叠与双层混合 CUDA Graph（G3），双模型绝对吞吐提升约 40%–44%，I/O 与 GPU 联合时间覆盖率达 92.5%–96.6%，逼近单盘 PCIe Gen4×4 物理极限，而算法相对优势反而由 +51.7% 进一步放大至 **+56.4%**。

```mermaid
flowchart TD
    REQ["请求 (batch=1)"] --> SCHED["SGLang 调度器 (dllm mixin / AR / EAGLE-3)"]
    SCHED --> FWD["模型前向 (block prefill · KV fusion)"]
    FWD --> GATE["MoE gate: logits -> top-8"]
    GATE --> ROUTE["阶段感知缓存近似路由 greedy_swap (λ8 / λ4)"]
    ROUTE --> PLAN["plan_waves: 驻留优先, 缺失专家按槽位分波"]
    PLAN --> PAGEIN["page-in: SSD -> 对齐缓冲 -> GPU 槽"]
    PAGEIN --> GEMM["fused MoE GEMM (Triton)"]
    GEMM --> FWD
    subgraph STORE["专家存储层"]
        SSD["safetensors / 9 MiB 连续单块 (SSD)"] --> DIO["O_DIRECT 对齐直读 (dio.py / io_uring)"]
        DIO --> PAR["并发读 depth=4 (adaptive READ_FIXED)"]
    end
    PAR --> PAGEIN
    subgraph RES["每层独立 GPU 专家槽"]
        LRU["LRUPolicy x48 层 (每层 K=32 槽)"]
    end
    PLAN <--> LRU
```

---

## 核心实验结果

### 1. 速度主结果（Spark GB10 同机成对，MT-Bench 80 题自然 EOS，32 槽纯 BF16 `O_DIRECT`）

| 指标 | Qwen3 AR（同底座 Pure G3） | **SDAR Phase-Aware `λ=0.007/0.018` (`th=0.85`)** | 相对同机 AR |
| --- | ---: | ---: | ---: |
| **Decode 吞吐** | 6.58 tok/s *(6.578)* | **10.29 tok/s** *(10.285)* | **+56.4%**（单 token 耗时 −36.0%） |
| **End-to-End 吞吐** | 6.15 tok/s *(6.151)* | **8.37 tok/s** *(8.372)* | **+36.1%** |
| 逐题加速比（中位，P25–P75） | — | **1.47×**（1.31–1.70） | 全 8 类全面提速（最高 2.09×） |
| 换入 / token | 77.47 | **44.59** | **−42.4%** |
| 物理读盘 / token | 0.681 GiB | **0.392 GiB** | **−42.4%**（`device/app ≈ 1.0000`, `buf=0`） |
| 相对优化前原基座（v2） | +39.8% *(4.71 → 6.58)* | **+44.1%** *(7.14 → 10.29)* | **80/80 逐 token & 逐层换入 0-ULP 一致** |

### 2. 精度主结果（A100 六项全量 16,823 题，32 槽 pinned，OpenCompass 官方协议）

| 配置 | MMLU | GSM8K | Math500 | HumanEval | MBPP | IFEval | 六项均值 | Δ vs static |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SDAR static**（官方 Table 1） | 82.8 | 91.4 | 77.8 | 87.2 | 71.6 | 60.6 | **78.57** | — |
| SDAR 0.85（无近似基线） | 82.6 | 91.1 | 75.2 | 87.8 | 72.4 | 58.6 | 77.95 | −0.62 pp |
| SDAR 0.85 + 统一 `λ=0.010` | 82.6 | 91.5 | 77.4 | 84.8 | 68.5 | 58.0 | 77.13 | −1.43 pp |
| **SDAR 0.85 + Phase-Aware `λ=0.007/0.018`** | **82.8** | **92.1** | **76.4** | **86.0** | **73.5** | **58.6** | **78.23** | **−0.33 pp (−0.42%)** |

> 相对同阈值无近似 `SDAR 0.85`，Phase-Aware 六项均值 **+0.28 pp**，代码两项（421 题）逐题配对双侧符号检验 **25/25（p=1.00）**，统计学上完全无损。

---

## 快速开始

完整环境搭建、模型准备与参数说明请见 **[docs/reproduction.md](docs/reproduction.md)**。

```bash
# 1. 从官方 sglang==0.5.23 一键重建纯净 G3 overlay（自动校验基线/目标 SHA256 并编译 C 扩展）
bash engine/apply_overlay.sh /path/to/site-packages/sglang ./overlay

# 2. 将 BF16 专家权重离线重打包为 9 MiB 连续单块（4 KiB 严格整倍对齐）
python engine/tools/pack_bf16.py --help

# 3. 在 Spark GB10 上运行纯 G3 完整 MT-Bench 80 题自然 EOS 同机成对测速
cp .env.example .env  # 按本机路径填写 SDAR_ROOT / MODEL_ROOT / PACK_ROOT
source .env && bash eval/speed_spark/launch_g3_80.sh
```

---

## 仓库目录导航

| 目录 | 内容简介 |
| --- | --- |
| **[engine/](engine/README.md)** | 终版 Pure G3 推理引擎：相对官方 SGLang 0.5.23 的 23 文件统一补丁、源码副本、零依赖 `io_uring` 与 0-ULP C 路由源码、9 MiB 连续打包器与一键构建脚本 |
| **[eval/speed_spark/](eval/speed_spark/README.md)** | Spark GB10 速度评测：80 题自然 EOS 成对脚本、0-ULP 对账报表、题单与 `O_DIRECT`/路由单测 |
| **[eval/accuracy_a100/](eval/accuracy_a100/README.md)** | A100 六项全量精度评测：`PinnedExpertStore`、15 文件 Phase-Aware overlay 补丁、多卡编排与逐题配对符号检验脚本 |
| **[analysis/](analysis/timeline_g3/README.md)** | 离线路由分析（Belady / logits 回放 / α-λ 诊断）与 G3 Nsight 硬件时间线并集复算包 |
| **[results/](results/README.md)** | 轻量主结果汇总（`REPORT_80.txt`、三代耗时表、A100 六项 `summary.json`、G0–G3 与盘速消融 CSV） |
| **[explorations/](explorations/README.md)** | 探索分支与反证（未合入 G3）：SM121 BF16 定制算子总线竞争反证、Block-FP8 Phase 1/2 原型、G2 消融对照 |
| **[docs/](docs/report/SDAR-Offload-Full-Report.md)** | **[完整技术报告](docs/report/SDAR-Offload-Full-Report.md)**、端到端复现指南与专题设计记录 |
| **[legacy/](legacy/README.md)** | 早期 v1（19 文件统一 λ）补丁基线与历史负结果尝试线索引 |

---

## 完整技术报告与延伸阅读

- **完整研究与系统报告**：[docs/report/SDAR-Offload-Full-Report.md](docs/report/SDAR-Offload-Full-Report.md)（含瓶颈刻画、Phase-Aware 理论归因、A100 六项全量评测、3.10 节 G3 共同基座优化、7.5–7.6 节三代演进与三层硬件吞吐物理极限精算）
- **交互式 Nsight 时间线并集摘要**：[analysis/timeline_g3/index.html](analysis/timeline_g3/index.html)
- **为何在 Pure G3 停机（硬件物理极限与算子反证）**：见报告 7.6 节与 [explorations/README.md](explorations/README.md)

## 致谢与协议

本项目基于 Apache-2.0 协议开源，见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。核心评测与代码修改建立在 [JetAstra/SDAR](https://github.com/JetAstra/SDAR)、[SGLang 0.5.23](https://github.com/sgl-project/sglang)、[Qwen3](https://github.com/QwenLM/Qwen3) 与 [OpenCompass](https://github.com/open-compass/opencompass) 之上。

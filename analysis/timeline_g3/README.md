# Spark 16 · BF16 32 槽共同基座 G3

**2026-12-30 定版**　AR 与 SDAR 共同使用原生 BF16 算子。非专家计算沿用分段 CUDA Graph，热波、冷波、单波三种常规 MoE 计算采用独立局部图。动态路由、LRU、读盘和填槽留在图外。G2 仅作消融，FP8、P0 与 P1-B 均未启用。

[完整技术报告](../../docs/report/SDAR-Offload-Full-Report.md) · [交互式时间线摘要](index.html) · [分组对照数据](comparisons.csv) · [空档复算](summary.csv)

## 如何理解性能数据

| 测量 | AR decode tok/s | S2 decode tok/s | 作用 |
|---|---:|---:|---|
| v2 → G0，80 题自然 EOS | 4.705 → 6.506 | 7.138 → 10.203 | 共同基座完成外层分段图时的全量结果 |
| v2 → G3，8 题同输出前缀 | 4.482 → 6.485 | 6.948 → 10.009 | 采用历史 v2 的同题同长度前缀，分别提升 44.70% 与 44.06% |
| G0 → G3，同轮 8 题交错 | 6.442 → 6.485 | 9.894 → 10.009 | 单独计算 MoE 局部图的边际变化 |
| G2 → G3，同轮 8 题交错 | 6.508 → 6.485 | 10.106 → 10.009 | 观察到 −0.36% / −0.96%，统一热波路径的取舍 |

G3 没有在本轮短测中取得最高总吞吐。定版选择统一的局部重放路径，保留原始权重精度和算子。短测每题最多生成 128 token，允许提前 EOS，AR 为 901 token、893 次前向，S2 为 811 token、572 次前向。后续完成的 Pure G3 完整 MT-Bench 80 题实测验收结果（AR 6.578 / S2 10.285 tok/s，+56.4%，80/80 0-ULP 一致）已归档于 [REPORT_80.txt](../../results/speed_mtbench80/REPORT_80.txt)。开启定制算子的 All-In 属于另一项实验。

**执行差异。** v2 已有单请求、每层 32 槽、BF16、O_DIRECT、LRU、并行读与 SDAR block prefill、KV fusion、Phase-Aware 路由。G0 增加 9 MiB 连续专家布局、io_uring READ_FIXED 自适应分片、48 个锁页传输缓冲、异步填槽、CPU 路由与槽映射、Hit-First 重叠和非 MoE 分段图。G1 录冷波与合并，G2 加单波，G3 再加热波。S2 的 T=8 外层注意力仍走 Eager。超出单波容量的层使用原多波路径。

## 时间线复算

单题第 5–20 个 decode 前向，两个模型各 16 次。AR 采用正常退出并核对通过的 `ns-ar-retry`，S2 采用 `ns-s2-g3`。检查全部 1,536 条层记录，其中 981 个混合层的热波均在读请求窗口中结束，3 个容量多波层不参加波内间隔统计。读请求窗口从首次提交到最后一次完成通知，GPU 活动包括 kernel、memcpy 和 memset。将两类活动分别合并后再算并集，避免重复计算重叠。

| G3 采样 | 读取窗口 GiB/s | 仅 I/O 窗口 ms | 重叠 ms | 仅 GPU ms | 均未覆盖 ms | 未覆盖占比 |
|---|---:|---:|---:|---:|---:|---:|
| AR | 5.80 | 106.08 | 17.54 | 29.79 | 5.40 | 3.40% |
| S2 | 5.73 | 51.59 | 24.83 | 37.19 | 9.22 | 7.50% |

未覆盖时间包括主机控制与测量开销，活动窗口也可能存在硬件空闲。无法从中推算 NVMe 或 DRAM 的物理饱和率。模型参考值取同盘短测高位 6.30 GiB/s、[GB10 标称 273 GB/s](https://www.nvidia.com/en-us/products/workstations/dgx-spark/)。按层取读取时间与可重叠热波权重读取时间的较大值，再加剩余专家权重和固定投影的理想读取时间。该参考忽略实际算子效率、填槽等，不能将差值当作可消除的空档。

## 复算和运行

本地在本目录执行以下两条命令。第一条复算时间线，第二条检查 8 题输入、前缀、记录哈希及计数，核查 80 题配对摘要并重新生成分组对照表。输出为 `summary.csv` 与 `comparisons.csv`。交互页保存相同数据的静态快照。

```bash
python3 -B analyze.py
python3 -B review.py
```

Spark 16 上的固定入口为 [spark/g3.sh](spark/g3.sh)。设置 `SDAR_MOE_LOCAL=3`、`SDAR_GB10_GEMV=0`、`SDAR_GB10_MOE=0` 并清除请求级模式切换。S2 取 `th=0.85`、`λ₈=0.007`、`λ₄=0.018`、提交权重 1.0。运行前比对 19 个文件哈希。公共的 `run.sh` 供固定入口调用。

- 已有运行目录可将 `G3_ROOT` 指向 `/path/to/sdar-workspace/runs/bf16-moe-graph-20261230`。从本包根目录运行 `bash spark/g3.sh check` 只验证环境。
- 新建独立目录时，将 spark 目录中的文件复制到原 runs 下的新子目录，进入该目录、清除 G3_ROOT 后运行 `bash g3.sh prepare`。依赖同级 `bf16-stage1-20261229` 与 `mtbench80-bf16-opt-20261229`、原模型及原运行环境。包不含模型、编译库、用户输入或生成原文。
- 入口接受模型 `ar` 或 `s2`、测试类型 `short`（单题 64 token）、`bench`（8 题）或 `80`（自然 EOS）和新结果目录名。示例为 `bash spark/g3.sh s2 bench g3-s2-8`。两个模型顺序执行。
- 80 题模式复用 12 月 29 日题单并调用 [check80.py](spark/check80.py)。校验输入、完整输出、逐步专家计数、图路径、O_DIRECT 回退和每层槽数。日志文件名中的 256 沿用旧命名，实际采样参数以题单和请求记录为准。归档时尚未运行纯 G3 的 80 题，不覆盖既有记录。

## 数据索引

- [同前缀核验](data/v2-g3-pairs.json) 每模型 8 项，保留输出 SHA-256、长度、计时和一致性标志。
- [80 题核验](data/audit80.json) 与 [计时明细](data/timing80.csv) 仅含 v2 和 G0。
- [局部图消融](data/bench-items.csv) 和 [64-token 验证](data/verified.json) 同时保留四个档位。
- [时间线提取代码](data/coverage.py) 使用原始 Nsight SQLite。原始文件保留在 Spark 上，随包的脱敏 CSV、JSON 足够复算本报告中的区间汇总。
- [文件核验记录](data/attest.json) 包含当日测量的运行文件摘要。`SHA256SUMS` 校验交付包初始状态，`spark/g3-runtime.sha256` 校验推理环境，二者用途不同。

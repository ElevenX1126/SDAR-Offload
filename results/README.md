# `results/` — 轻量实验主结果与证据归档

本目录仅保留可直接用于复核报告表格与作图的轻量机器可读摘要（TXT / JSON / CSV / MD），不包含 GB 级原始模型权重、9 MiB 连续单块包、原始 Nsight SQLite 或逐题大体积生成正文。

## 目录内容

### 1. [`speed_mtbench80/`](speed_mtbench80/) — Spark GB10 MT-Bench 80 题自然 EOS 同机成对测速
- [`REPORT_80.txt`](speed_mtbench80/REPORT_80.txt)：**终版 Pure G3 80 题正式对账报表**（含 v2 12/24、G0 12/29、Pure G3 12/30、D_allin 12/30 四代全表、8 大题类分解、`output_ids=80/80` 与 `step_loads=80/80` 0-ULP 校验、`dev/app` 与 `buf=0` 完整性校验）
- [`code_manifest.sha256`](speed_mtbench80/code_manifest.sha256)：Pure G3 80 题实际跑分启动前锁定的运行态代码 SHA-256 指纹清单
- [`v2_mtbench80_summary.json`](speed_mtbench80/v2_mtbench80_summary.json)：优化前原基座（v2，12/24）80 题完整摘要
- [`audit80.json`](speed_mtbench80/audit80.json)、[`paired80.csv`](speed_mtbench80/paired80.csv)、[`timing80.csv`](speed_mtbench80/timing80.csv)：v2 → G0 逐题配对与细粒度耗时明细

### 2. [`accuracy_a100/`](accuracy_a100/) — A100 六项全量 16,823 题精度评测摘要
每个子目录均包含 `summary.json`、`frozen.json`、`manifest-summary.json`、`generation-anomalies.json` 以及上游版本/源码指纹（`b4-upstream.json`、`source-sha256.txt`）：
- [`code2/`](accuracy_a100/code2/)：HumanEval（164 题）+ MBPP（257 题）
- [`3bench/`](accuracy_a100/3bench/)：GSM8K（1,319 题）+ Math500（500 题）+ IFEval（541 题）
- [`mmlu/`](accuracy_a100/mmlu/)：MMLU（14,042 题）

### 3. [`ablations/`](ablations/) — 基座消融、盘速参考与附录 C 全量证据摘要
- [`bench-summary.csv`](ablations/bench-summary.csv) / [`bench-items.csv`](ablations/bench-items.csv)：G0 / G1 / G2 / G3 局部图 8 题同轮交错消融数据
- [`optimization8.csv`](ablations/optimization8.csv)：共同基座各阶段（Opt-1 ~ Opt-5B）渐进加速拆解
- [`timeline-summary.csv`](ablations/timeline-summary.csv)：Nsight 硬件时间线并集覆盖摘要
- [`nvme_benchmark.md`](ablations/nvme_benchmark.md)：Spark 16 单盘 NVMe `O_DIRECT` 裸盘吞吐基准（6.30 GiB/s 实测峰值）
- [`official_baseline_table.json`](ablations/official_baseline_table.json)：SDAR 官方论文 Table 1 静态精度对照表
- [`evidence/`](ablations/evidence/)：Phase-Aware 全系列消融与基线对照摘要（`pure-step-2x2-code2.md`、`ablation-6group-code2.md`、`s2-th085-6bench.md`、`unified-5gpu-code2.md`、`noswap-th085-baseline.md`、`lookahead-probe.md`、`layer-lambda-code2.md`、`cw3-lam010-th085-6bench.md`、`g4-th085-6bench.md`、`spark11-mtbench80-unified-lam.md`、`spark11-mtbench80-alpha042.json`、`a100-unified-lam010-rep1.json`、`a100-unified-lam010-rep2.json`）

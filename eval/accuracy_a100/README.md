# `eval/accuracy_a100/` — A100 六大基准 16,823 题全量精度评测套件

在单卡 Spark GB10 上以 SSD 读盘执行 16,823 题全量精度评测耗时过长；由于 SSD 卸载仅引入 I/O 延迟、不改变数值计算结果，本目录在 NVIDIA A100 多卡节点上通过主机锁页内存 **`PinnedExpertStore`** 严格模拟每层 32 槽 LRU 与完全一致的 Phase-Aware 路由规则，按 OpenCompass 官方协议完成六项基准（MMLU、GSM8K、Math500、HumanEval、MBPP、IFEval）全量评测。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| [`overlay/sglang-0.5.23-to-a100-phase-aware.patch`](overlay/sglang-0.5.23-to-a100-phase-aware.patch) | 相对官方 `sglang==0.5.23` 的 15 文件精度评测补丁（Phase-Aware `λ₈/λ₄`、`PinnedExpertStore`、KV Fusion） |
| [`overlay/SHA256SUMS`](overlay/SHA256SUMS) | 15 个已打补丁 SGLang 文件的 SHA-256 校验清单 |
| [`overlay/files/sglang/`](overlay/files/sglang/) | 15 个完整源码副本，可直接校验与查阅 |
| [`scripts/backing_store.py`](scripts/backing_store.py) | 主机锁页内存 32 槽 LRU 专家仿真存储（零数值近似、与 SSD 逻辑换入轨迹完全等价） |
| [`scripts/run_sdar.py`](scripts/run_sdar.py) / [`scripts/score_sdar.py`](scripts/score_sdar.py) | 批量推理与 OpenCompass 协议计分脚本 |
| [`scripts/launch_code2.sh`](scripts/launch_code2.sh) / [`launch_3bench.sh`](scripts/launch_3bench.sh) / [`launch_mmlu.sh`](scripts/launch_mmlu.sh) | 三套全量评测启动脚本（代码 2 项 421 题、推理/指令 3 项 2,360 题、MMLU 14,042 题） |
| [`scripts/pilot_evaluator.py`](scripts/pilot_evaluator.py) / [`stage_hot.py`](scripts/stage_hot.py) / [`sdar-dllm.yaml`](scripts/sdar-dllm.yaml) | 预研评测器、预热脚本与 SDAR `block_size=4` 配置文件 |
| [`orchestration/`](orchestration/) | 多卡并发调度、扫描消融（统一 `λ` vs Commit 保护 vs `λ₈/λ₄` 组合）与逐题配对统计脚本 |

## 核心精度结果索引

全部轻量汇总结果（`summary.json`、`frozen.json`、`manifest-summary.json`、`generation-anomalies.json`）已归档于 [`results/accuracy_a100/`](../../results/accuracy_a100/)：

- **代码两项**（HumanEval + MBPP，421 题）：[`results/accuracy_a100/code2/summary.json`](../../results/accuracy_a100/code2/summary.json) — Phase-Aware `86.0 / 73.5`（vs `SDAR 0.85` 逐题双侧符号检验 25/25，`p=1.00`）
- **推理与指令三项**（GSM8K + Math500 + IFEval，2,360 题）：[`results/accuracy_a100/3bench/summary.json`](../../results/accuracy_a100/3bench/summary.json) — Phase-Aware `92.1 / 76.4 / 58.6`
- **通用知识**（MMLU，14,042 题）：[`results/accuracy_a100/mmlu/summary.json`](../../results/accuracy_a100/mmlu/summary.json) — Phase-Aware `82.8`（追平官方静态基线）

## 校验 15 文件源码完整性

```bash
cd eval/accuracy_a100/overlay/files
shasum -a 256 -c ../SHA256SUMS
```

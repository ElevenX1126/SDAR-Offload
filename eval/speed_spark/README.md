# `eval/speed_spark/` — Spark GB10 速度评测与 0-ULP 对账套件

本目录包含在端侧单卡统一内存平台（NVIDIA DGX Spark / GB10 + 单盘 NVMe SSD）上复现 **MT-Bench 80 题自然 EOS 同机成对测速** 的完整脚本、题单、底层通用模块与单测。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| [`launch_g3_80.sh`](launch_g3_80.sh) | Pure G3（`SDAR_MOE_LOCAL=3`）80 题完整自然 EOS 启动脚本，依次执行 SDAR Phase-Aware (`λ₈=0.007, λ₄=0.018, th=0.85`) 与同底座 Qwen3 AR，记录启动前代码 SHA-256 与 `/proc/meminfo` Page Cache 增量 |
| [`check_g3_80.sh`](check_g3_80.sh) | 非侵入式进度巡检脚本（查看进程状态、`ITEM_COMPLETE` 计数、Graph 捕获日志与汇总报表） |
| [`report_g3_80.py`](report_g3_80.py) | 80 题四代对照报表生成器（v2 12/24 vs G0 12/29 vs Pure G3 12/30 vs D_allin 12/30），自动核验 `output_ids=80/80`、`step_loads=80/80`、`dev/app` 与 `buf=0` |
| [`run_fixed.py`](run_fixed.py) / [`benchmark.py`](benchmark.py) | 固定题单驱动入口：注入 `pager_timing` 与 `bf16_uring_store`、校验冷缓存隔离、记录逐 step `steps.jsonl` 与逐题 `requests.json` |
| [`common/`](common/) | `run_case_impl.py`（文件缓存控制与流式请求执行）、`validate.py`（运行完整性校验）、`test_dio.py` |
| [`manifests/`](manifests/) | 固定 MT-Bench 80 题评测清单：`ids.txt`、`manifest_256.json`、`reference_256.json` |
| [`tests/`](tests/) | 4 个本地回归单测：`test_align.py`（4 KiB 对齐）、`test_dio.py`（`O_DIRECT`）、`test_parallel.py`（并发读取）、`test_scope.py` |

## 运行方式

1. 先按 [`docs/reproduction.md`](../../docs/reproduction.md) 构建 Pure G3 overlay 与 9 MiB 连续单块专家包；
2. 配置并加载根目录 `.env`（设置 `SDAR_ROOT`、`MODEL_ROOT`、`SDAR_BF16_PACK_ROOT`、`EXPERT_BENCH_DEVICE_STAT`）；
3. 运行本地单测与完整 80 题测速：

```bash
# 运行单测
PYTHONPATH="$SDAR_ROOT/overlay:eval/speed_spark:eval/speed_spark/common" \
    python3 -m unittest discover -s eval/speed_spark/tests

# 启动 80 题同机成对测速（建议在独立输出目录中执行）
bash eval/speed_spark/launch_g3_80.sh
```

Pure G3 80 题实测验收原文已归档在 [`results/speed_mtbench80/REPORT_80.txt`](../../results/speed_mtbench80/REPORT_80.txt)。

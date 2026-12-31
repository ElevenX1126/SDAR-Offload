# experimental：尝试线索引（不复制代码）

下表各项**都不在正式 overlay 中**（正式 executor 为 14bc6cea）。路径相对 `artifacts/execution/`。尝试线的实现方式多为 `patch_*.py`：在运行目录里对 overlay 的 executor.py 做字符串替换，并用 `SDAR_LAMBDA_*` 等环境变量开关。12/10 的 80 题 launch.sh 会把这些变量全部 unset。

| 尝试 | 代码位置 | 开关 | 结论（一句话） |
| --- | --- | --- | --- |
| **软尾部惩罚 / 行损失上限**（λ 变体 1） | `20261209/sdar-lambda-iteration/implementation/`：`patch_methods.py`、`patch_row_loss.py`、`patch_native_norm.py`、`patch_fast*.py`、`sdar_lambda_fast{,_soft}.{cc,py}`（C++ 快速选择器）、`test_{lambda,soft}_fast.py`；结果 `results.json`、`offline-*.json`、`speed-*.json` | `SDAR_LAMBDA_TAIL_BETA`、`_TAIL_TRIGGER`、`_ROW_LOSS_CAP`、`_FUSED_PRICE`、`_NATIVE_NORM_BLEND`、`_FAST_LIBRARY` | 候选 λ=0.02 + row_loss_trigger 0.1 + tail_bonus 4：两批 32 道代码题合计 46→47/64（pilot 23→22，held-out 23→25），稳定少读约一成 SSD（32×256 定长 tok/s 8.14→8.70）。缺少与原版 0.010 的直接对照和全量精度，**未采纳** |
| **相对尾部 / 混合 / 原生增益份额**（λ 变体 2） | `20261209/sdar-lambda-iteration-2/implementation/`：`patch_route.py`、`replay_guard_fine.py`、`check_route.py`；结果 `online-{relative018,relative020,mix037}-*.json`、`offline-*.json` | `SDAR_LAMBDA_RELATIVE_TAIL`、`_NATIVE_GAIN_SHARE`、`_NATIVE_NORM_BLEND` | 代码题配对 McNemar p 在 0.6～1，没有显著差异；代码与 MT-Bench 的收益方向不稳定，**未采纳** |
| **Top-1 保护** | 离线：`20261204/sdar-lambda-top1-protection-replay.json`（脚本未找到）；在线：`20261209/sdar-lambda-iteration/implementation/patch_row_loss.py`（`SDAR_LAMBDA_PROTECT_TOP*`）；实测 `20261209/sdar-code32-top1-odirect/results.json` | `SDAR_LAMBDA_PROTECT_TOP1` | 离线可以消除 Top-1 被替换，换入预算基本不变；Spark 32 道代码题救回 2 题、丢 3 题（23/32→22/32），**净通过没有改善** |
| **GPU λ**（单 Triton kernel） | `20261204/gpu-lambda-route/`：`gpu_lambda.py`、`install_trial.py`、`replay.py`、`gpu_bench.py`、`run_trial.sh`、`summarize.py`、`results.json` | `SDAR_GPU_LAMBDA` | 严格路由等价**未通过**（专家顺序/换入有差异，约 92% 调用回退 CPU），decode 中位数仅 −3.05%，**暂停** |
| **α 撤销无效替换（UNDO）** | 在线：`20261210/alpha-undo-online/`（`patch_undo.py`、`test_undo.py`、`compare_undo.py`、`launch.sh`、`summary.json`）；A100：`20261210/alpha-undo-a100/README.md`；离线：`20261210/alpha-useless-swap/`（脚本已拷到 `../routing_analysis/`） | `SDAR_BOUNDARY_SWAP_UNDO=1` | A100 上 α=0.42+UNDO 的 MBPP 175→161（相对无 swap p≈0.007），HumanEval 139→137，**反而更差**，放弃 |
| **硬 cap** | **在正式代码里**：`SDAR_BOUNDARY_SWAP=cap` + `SDAR_BOUNDARY_SWAP_CAP`；结果 `20261204/sdar-swap-budget-13-summary.json` | — | 表观高吞吐被重复输出推高，不如有弹性的 α/λ；只用于分析取舍 |
| **MoE 输出复用** | `20261201/sdar-b4-moe-output-reuse/`：`moe_output_reuse.py`、`install_overlay.py`、`execute.sh`、`control/`、`reuse/` | `SDAR_MOE_OUTPUT_REUSE=1` | 块内 hidden 余弦 ≥0.99 的稳定位置复用 MoE 输出，三题只跳过 1.81% 的 decode MoE 行，**没有验证出稳定加速** |
| **DCD** | `20261127/sdar-dcd/`：`dcd-overlay-local/`、`dcd-patch.tar.gz`、`validate_dcd.py`、`executor.py`、`ssd_benchmark.py`（历史 route logger） | — | **已废弃**。11/27 名称含 sdar-dcd 的 b4 结果实际跑的是 clean KV-fusion，没有用 DCD |
| 串行 pager 读源试验（mmap 等） | `20261204/pager-read-trial/`：`page_sources.py`、`pager_bench.py`、`install.py`、`summarize.py` | — | mmap 首题 prefill 从 29.9 s 增到 177.8 s，没有形成综合收益；正式口径改用 O_DIRECT + depth 4 并行 `preadv` |
| 旧 executor（λ=0.012/th0.7 时期） | `20261207/sdar-b4-lam012-th07-a100-dlc/executor.py`、`prepare_run.py` | — | 历史版本，供追溯；正式版以 14bc6cea 为准 |

主线结论：原版贪心 **λ=0.010**（A100 六项均优于 α=0.60）。相对同阈值 0.8 无 swap，HumanEval/MBPP 仍分别低 2.44/2.33 pp。

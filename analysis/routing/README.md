# routing_analysis：离线路由分析工具

均原样拷自 `artifacts/execution/`，**未修改**。大 trace（`steps.jsonl`、`steps.jsonl.logits.bin/.npy`）没有拷贝，下面注明了数据所在位置。

> [!NOTE]
> `route-trace.patch` / `route-logits.patch` 的功能（`route_trace_enabled`、`note_route` 记录驻留前后状态、gate logits 落盘）**已经并入正式 overlay**（`ssd_benchmark.py` + `sdar_moe.py` 的 `note_logits`）。在正式 overlay 上设置 `SDAR_TRACE_ROUTES=1` 即可采集，不需要再打这两个补丁。保留它们是为了复现 11/30 的历史流程。

## route_trace/（11/30，来源 `artifacts/execution/20261130/sdar-b4-route-trace/`）

| 文件 | 用途 | 输入 |
| --- | --- | --- |
| `route-trace.patch` / `route-logits.patch` | 历史补丁：给当时的 overlay 加逐层路由 trace 和 router logits 落盘 | — |
| `README-route-logits.md` | logits 采集的部署与校验说明（原文） | — |
| `benchmark_trace.py` / `execute_trace.sh` | 三题 trace 采集（fused/unfused）。sh 硬编码 `$HOME/sdar`、`hostname=spark-gb10-b` | 12 机模型 |
| `analyze_routes.py` | 读 trace，生成热力图数据，用 `heatmap-template.html` 渲染 `route-heatmap.html`。`python analyze_routes.py <trace_root> --template heatmap-template.html --visual out.html` | `…/20261130/sdar-b4-route-trace/{fused,unfused}/` |
| `replay_policies.py` | 离线回放替换策略（LRU/LFU/LRU-2/Decayed-LFU/Belady OPT）和逐层容量分配 | 按 `Path(__file__).parent/fused` 定位，需要把脚本放回原目录，或建软链到 `…/20261130/sdar-b4-route-trace/fused` |
| `smoe_substitution_replay.py` | SMoE 风格 b 位置替换回放（exact 与 substitution 两种），64 槽 LRU | 同上（`fused`） |
| `analyze_logits.py` | rank-k margin（第 8 与第 9 名 logit 差）分布，以及 boundary_swap 可行性。`python analyze_logits.py <trace_dir>` | `…/20261130/sdar-b4-route-trace/fused-logits/` |

## alpha_useless_swap.py（12/10，来源 `artifacts/execution/20261210/alpha-useless-swap/`）

统计 α 替换中“无效替换”的比例：被换掉的专家仍被同一层前向的其他行需要，最终照样换入，只损失了精度。
用法：`python alpha_useless_swap.py <trace 目录> <out.json> [排除的 rid,逗号分隔]`，trace 需要带 `steps.jsonl.logits.bin`。原目录有 3 题和 13 题的结果 json 与 README。

## lambda_offline/：λ 回放与等价性（12/04、12/09）

这些脚本都用 AST 从 `overlay/.../executor.py` 中**抽出正式的 `greedy_swap`** 作为参考实现，再与实验实现或离线变体比对。因此也可以当作“任何 λ 重写版本是否与正式版逐决策一致”的测试框架来复用。

| 文件 | 来源 | 用途 | 输入 |
| --- | --- | --- | --- |
| `gpu_lambda_replay.py` | 20261204/gpu-lambda-route/replay.py | GPU 单 kernel λ（`gpu_lambda.py`，实验）与 CPU `greedy_swap` 的逐调用比对。`python gpu_lambda_replay.py <run 目录> <trace 目录>` | 需要先把 `gpu_lambda.py` 装进 overlay（见原目录 install_trial.py） |
| `test_lambda_fast.py` | 20261209/sdar-lambda-iteration/implementation/ | C++ 快速选择器（`libsdar_lambda_fast.so`，实验）与 `greedy_swap` 在录制输入和人为平局输入上的完整路由/选择序列比对，并计时 | `~/sdar/runs/sdar-trace14-natural-20261204-025810/trace14`（12 机）+ cwd 下的 `overlay/` |
| `test_soft_fast.py` | 同上 | 同上，针对软尾部惩罚版（`sdar_lambda_fast_soft`） | 同上 |
| `replay_guard_fine.py` | 20261209/sdar-lambda-iteration-2/implementation/ | λ 变体（行损失保护/相对尾部/混合等）的离线细扫，`frozen`/`stateful` 两种模式 | 同上 trace14 |
| `check_route.py` | 同上 | 在线路由目标（patch_route 之后的 executor）与离线选择器（replay_guard_fine）的一致性检查 | 同上 |

原目录中的实验实现（`sdar_lambda_fast*.cc/.py`、`patch_*.py`、`gpu_lambda.py`、`install_trial.py`）没有拷贝，索引见 `../experimental/README.md`。

## 相关结果 json（只做索引）

- `artifacts/execution/20261201/sdar-b4-opt-routing-replay.json`、`sdar-b4-cache-plus-routing-replay.json`：OPT 上界和“缓存+路由”叠加回放
- `artifacts/execution/20261204/sdar-layer-union-and-page-in.json`、`sdar-page-in-bottleneck.json`、`sdar-swap-budget-13-summary.json`、`sdar-lambda-top1-protection-replay.json`
- `artifacts/execution/20261209/sdar-lambda-iteration{,-2}/offline-*.json`

**缺失**：生成 `sdar-lambda-top1-protection-replay.json`、`sdar-swap-budget-13-summary.json` 和 20261201 两份 replay json 的脚本在本地 artifacts 中没有找到（推测在远端或已内联执行）。

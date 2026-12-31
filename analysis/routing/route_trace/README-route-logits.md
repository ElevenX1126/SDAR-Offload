# 带 router logits 的三题 trace 采集

目标：在现有 fused b4 0.80 route trace 之上，额外落盘每 (token, layer) 的**完整 router logits**，
用来离线计算两件事，判断 edgemoe 的 SMoE / boundary_swap 能否迁移到 SDAR：

1. **rank-k margin**（第 8 vs 第 9 名专家的 logit 差）——edgemoe 替换便宜的根基；
2. **boundary_swap 可行性**——b 位置的缺失专家里，有多少能换成「分数接近边界」的驻留专家，
   以及这些替换落在第几 rank、占多少权重。

## 文件

| 文件 | 作用 |
|---|---|
| `route-logits.patch` | 在 `route-trace.patch` 之上追加 logits 采集（两个 hunk） |
| `benchmark_trace.py` | 现有采集脚本，无需改（已设 `SDAR_TRACE_ROUTES=1`，复用触发 logits） |
| `execute_trace.sh` | 现有执行脚本，无需改 |
| `analyze_logits.py` | 采集后的离线分析（rank-k margin + boundary_swap 回放） |

## 部署（在 12 机 `~/sdar` 的 SGLang 树里）

```bash
# 1. 先确认 route-trace.patch 已应用（route_trace_enabled 已存在）
# 2. 定位模型里的 gate 调用，确认 hunk B 的锚点
grep -n "router_logits = self.gate" sglang/srt/models/*moe*.py

# 3. 应用追加补丁
cd <sglang-tree>
git apply route-logits.patch    # 若行号对不上，手动改 hunk B 的锚点

# 4. 跑现有三题 trace（本目录的 execute_trace.sh 或 benchmark_trace.py）
```

产物：`{output}/steps.jsonl`（每条 route 多 `logits_row` / `logits_shape` 字段）
加 `{output}/steps.jsonl.logits.npy`（fp16 `[num_routes, T, E]`，行索引与 `logits_row` 对应）。

## 校验

- `npy` 行数 = 所有 route 记录总数；
- 每个 fused route 的 `logits_shape` 应为 `[8, 128]`（8 位置 × 128 专家）；
- 抽查：对某个 route 的 `logits[n]` 取 top-8，应与该 route 的 `topk_ids` 前 8 一致。

## 分析

```bash
python3 analyze_logits.py <output>
```

输出：rank-k margin 分布、b 位置 boundary_swap 可替换的缺失专家数（按 rank 分桶）、
以及被替换项占的 softmax 权重占比（对照 edgemoe 的「替换 26.6% picks / 22.3% 权重 / 11.1% rank-1」）。

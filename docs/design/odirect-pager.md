# SSD 专家读取：O_DIRECT 直读与 page cache 排除

日期：2026-12-07（Asia/Shanghai）
运行目录：`/path/to/sdar-workspace/runs/sdar-odirect-20261207`

## 目的

现有 mini-bench 的「每请求 cold」只保证 prefill 冷读：prefill 把工作集读进 page cache 后，decode 的专家换入大多命中缓存。本次把专家权重读取改为 O_DIRECT，所有 miss 直接落盘，验证对速度、口径和 token 输出的影响。

## 实现

- 开关：`SDAR_SSD_O_DIRECT=1`。
- `dio.py`（overlay 内）：按 shard 预计算专家张量偏移的 4KB 余数；读取时把窗口下对齐到 4KB，长度上取整，用预分配的匿名 `mmap`（页对齐）配合 `os.preadv` 读入，再切出所需区间。
- 该模型 48 个 shard 的专家张量各自共享一个固定余数（2672 或 3064 字节），张量长度均为 4KB 整数倍；对齐窗口最多多读 8 KiB。
- 任何 shard 若余数不唯一或对齐窗口越界，自动回退到原来的 buffered `pread`。
- 并行：复用既有 `PAGER_READ_DEPTH`；depth>0 时由 `parallel_store.py` 用 mmap 缓冲并发读取。
- 启动时每打开一个 shard 打印 `O_DIRECT open <path> residue=<r>`，可审计。

## 验证

| 检查 | 结果 |
| --- | --- |
| `device_read_bytes / pager_read_bytes`（decode） | buffered 0.12 → **O_DIRECT 1.00** |
| 进程 PageCache 增量（整个 arm） | od_d4 **+892 KiB**，od_d8 **+940 KiB**（od_d0 −31.6 GB，因为 cold 重置后不再回填） |
| 输出 token 与 buffered 基线 | **7/7 完全一致** |
| buffered 基线与 12/07 sweep 的 `l15_128` | **7/7 完全一致**（复现成立） |

## 结果

7 题、`max_new_tokens=128`、32 槽、λ=0.015、greedy、固定长度。

| arm | prefill (s) | decode (s) | decode page-in (s) | tok/s | wall 合计 (s) | dev/app |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| buffered, depth 0 | 170.0 | 106.2 | 57.4 | 8.44 | 277.0 | 0.12 |
| O_DIRECT, depth 0 | 52.4 | 116.1 | 69.9 | 7.72 | 169.4 | 1.00 |
| O_DIRECT, depth 4 | 37.4 | 117.7 | 65.7 | 7.61 | 155.8 | 1.00 |
| **O_DIRECT, depth 8** | **34.7** | **116.4** | **64.0** | **7.70** | **151.8** | **1.00** |

读吞吐（按 app 字节除以 read service 时间）：buffered prefill 1.33 GiB/s（198 GiB / 149.3 s）；O_DIRECT depth 0 prefill 4.34 GiB/s、decode 4.39 GiB/s；O_DIRECT depth 8 prefill 5.80 GiB/s。

## 结论

1. **page cache 对 decode 的真实贡献只有 8~13 s / 896 token（decode 的 7~11%）**，远小于先前按 1.3 GiB/s 外推的 3.5 倍。原因是 O_DIRECT 串行读取实测约 4.4 GiB/s，之前的 1.3 GiB/s 是 buffered 冷读的双拷贝瓶颈，不是 SSD 带宽。
2. **buffered 冷读比 O_DIRECT 更慢**：同一份 prefill 数据，buffered 149.3 s，O_DIRECT 44.9 s。page cache 的「命中」收益在 decode 端被双拷贝成本部分抵消，在 prefill 端则完全是净亏损。
3. **depth 只对 prefill 有效**（52.4 → 34.7 s）；decode 在 depth 0 已接近带宽饱和，depth 4/8 无额外收益。
4. **端到端 O_DIRECT 反而快 1.82x**（wall 277.0 → 151.8 s），在完全排除 page cache 的同时没有牺牲 token 输出。
5. 因此后续速度实验可以直接采用 O_DIRECT 作为正式口径；`device_read_bytes == pager_read_bytes` 也满足「应用读取量与物理 SSD 读量分开报告」的要求。

## 复现

```bash
cd /path/to/sdar-workspace/runs/sdar-odirect-20261207
bash run_odirect.sh          # buf_d0 / od_d0 / od_d4 / od_d8
python3 summarize.py .
```

相关 O_DIRECT 实测结果摘要见 [odirect-mt7-results-20261207.md](odirect-mt7-results-20261207.md) 与 [odirect-256-results-20261208.md](odirect-256-results-20261208.md)，对应实现代码位于 [eval/speed_spark/](../../eval/speed_spark/README.md)。

## 待办

- 用 O_DIRECT 口径重跑 13 题 mini-bench 与六组 α/λ 臂，重新配平速度对。
- 验证 A100 精度矩阵是否需要同步（pinned CPU 路径不涉及 SSD，预计不受影响）。

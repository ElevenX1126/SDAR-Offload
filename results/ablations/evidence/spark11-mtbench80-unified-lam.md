# Spark 11 MT-Bench 80（首轮）：AR vs SDAR λ=0.010，32 槽 O_DIRECT（2026-12-10）

远端：`/path/to/path/to/sdar/runs/spark11-mtbench80-first-32slot-odirect-20261210-PQjnMb`。80 题单轮、自然 EOS、`max_new_tokens=1024`、greedy（top_p 0.95 不生效）、32 槽、O_DIRECT、depth 4、每请求 cold reset。AR = Qwen3-30B-A3B-Instruct-2507；SDAR = B4 th 0.8 + λ=0.010（greedy_swap，DENOISE 作用域）。本地仅拷回 requests/steps，`summarize.py` 在本地运行。

| | AR | λ=0.010 |
| --- | ---: | ---: |
| 输出 token（撞 1024 上限题数） | 39,455（12） | 18,304（1） |
| decode 前向 / TPF | 39,375 / 1.00 | 10,840 / 1.69 |
| prefill / decode（s） | 422.6 / 8,605.9 | 421.4 / 2,432.7 |
| decode tok/s | 4.59 | 7.52（+64.1%） |
| 端到端 tok/s（token / Σwall） | 4.35 | 6.38（+46.6%） |
| 逐题 (wall−ttft) tok/s 比 | — | 中位 1.56（P25 1.29，P75 2.10） |
| 换入/token | 77.5 | 42.5 |
| decode 设备读（GiB），dev/app | 26,898，1.00 | 6,848，1.00 |

注意：两模型回答长度不同（AR 是 SDAR 的 2.16 倍），总 wall 之比（9,065 vs 2,869 s）主要反映回答长度差异，不能当作同任务加速。无 judge 分。12 机同目录仅跑了 λ=0.010。

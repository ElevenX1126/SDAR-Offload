# `legacy/` — 早期基线补丁、旧版并行读盘器与负结果索引

本目录用于保留项目演进早期的参考基线与研究试错档案，日常部署与复现请直接使用根目录的 [`engine/`](../engine/README.md)（Pure G3 终版）。

## 内容

- [`sglang-0.5.23-v1/`](sglang-0.5.23-v1/)：早期 v1 统一 $\lambda$ 阶段针对官方 `sglang==0.5.23` 的 19 文件补丁包、源码副本、`apply_overlay.sh` 与 `SHA256SUMS`（供历史比对，不含后续 Phase-Aware 非对称 $\lambda$ 与 Pure G3 共同基座优化）。
- [`parallel_store.py`](parallel_store.py)：早期 v1/v2 阶段基于 Python `ThreadPoolExecutor` + `preadv` 的 `depth=4` 并行读盘器（3.2 节所述基础版模块；终版 Pure G3 已由 `engine/runtime_modules/bf16_uring_store.py` + `_uring_reader_v3.c` 替代）。
- [`experimental_notes.md`](experimental_notes.md)：早期探索负结果汇总（KV 压缩、投机/树解码、静态热点锁槽、早期块大小与阈值排查等），与完整报告第 9 章相互印证。

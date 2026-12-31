# Spark 16 · Block-FP8 专家换入

本目录单独生成 SGLang overlay。原有 BF16 补丁、原始 safetensors、Phase 1 权重和已完成的运行目录均可保留。

## 现成文件

Spark 16 的本次目录是 `/path/to/sdar-workspace/runs/phase2-fp8-20261229`。本次生成的 `overlay/` 及 `packs/` 已经可用。两套模型仍指向 `/path/to/models` 中后缀为 `-Experts-FP8-B128` 的 Phase 1 目录。模型加载器读取非专家参数，换入路径通过 `SDAR_FP8_PACK_ROOT/<模型目录名>/` 读取下列文件。

- `experts.bin` 按层、专家、gate/up/down 的顺序存放 E4M3FN 字节。全文件没有文件头或填充。偏移公式为 `(layer * 128 + expert) * 4718592`。
- `scales.safetensors` 含两个 FP32 表，形状分别为 [48,128,12,16]、[48,128,16,6]。进程首次使用时按模型和设备缓存，各层仅持有本层的视图。加载时按逻辑专家编号取缩放因子，与权重写入同一物理槽。
- `manifest.json` 记录布局、校验和及来源。启动核验配置、索引、分片大小与修改时间、打包文件大小与修改时间以及缩放表摘要。整包哈希在打包后回读验证，启动时不扫描 27 GiB。若源文件发生变动，应先核对快照，使用独立新目录重新生成。

## 代码与验证

- `install.py` 复制指定的 SGLang 源目录并应用增量，导出 `phase2.patch` 和 `sources.json`。对 Phase 1 记录的 method 和 ssd_store 做哈希检查。保留原 executor、路由逻辑、LRU 与读取深度。FP8 支持串行换入和已有的有界读取器。
- `pack.py` 根据 Phase 1 转换清单核对全部 FP8 分片。每个模型写到新临时目录，回读通过后改名，遇到已存在目录停止。
- `verify.py` 的 forward 检查在第 8 层比较分页与同一 FP8 模型的非分页 Triton 输出。slots 检查逐层换入 128 个专家，并对照原 FP8 分片检查全部槽的两个权重和两个缩放张量。它会读取原分片作为独立参考。读盘计数只对换槽窗口取差，不用于推算 decode 速度。
- `env.sh`、`pack.sh`、`verify.sh` 保存本次运行配置与命令。它们指向已有的 Spark 16 目录，不在该目录重复执行。另建运行目录时同步调整 env.sh 的 RUN。共享机器任务按项目工作约定安排。
- `test_local.sh` 接收 SDAR 项目根路径。它利用项目保存的两版读取器进行本地 CPU 测试，依赖 Python 3.11+、PyTorch、safetensors 和 os.preadv。测试使用临时小模型和普通文件读取。

本地执行回归可用

```bash
bash test_local.sh /path/to/SDAR-Offload
python3 test_runner.py
```

## 供后续整模型测试使用

`prepare_runner.py` 仅生成独立入口，不启动模型。使用与 12 月 22 日脚本兼容的 experiment 目录为输入，并给出新的输出目录。输出的 `run_fixed.py` 和 `benchmark.py` 按原接口接收模式、清单、参考配置、输出目录、题号文件、读取深度。它们改用 FP8 模型与对应分词器，冷缓存检查指向真正的 `experts.bin`，保留原采样与路由参数。此入口只做了本地选择逻辑和语法检查，未跑正式评测。

```bash
python3 prepare_runner.py /path/to/experiment /path/to/new-entry
```

使用时 `PYTHONPATH` 中本次 `overlay` 必须先于旧版本及 experiment 目录，`SDAR_FP8_PACK_ROOT` 指向本次 `packs`。保持 `SGLANG_SSD_EXPERT_OFFLOAD=1`、`SDAR_SSD_O_DIRECT=1`、`SDAR_HIT_FIRST_MODE=baseline`，在调度进程启用 `pager_timing.install(4)`。该调用延续已有四路读取，进入 GEMM 前等待本波换入全部完成。直接使用原测速脚本仍可能选回 BF16 模型。

本次 env.sh 为确定性槽位验证关闭了近似路由。后续若测试 Phase-Aware，请单独恢复对应基线的路由配置。应先进行两个模型的完整引擎加载与短生成检查。不要将功能测试的计数当成正式 MT-Bench 结果。

## 离线核对记录

证据包解压后在根目录执行 `python3 code/check_results.py evidence`。若本地保留 Phase 1 的两份转换清单，追加 `--phase1 <清单所在目录>` 还可以交叉核对两阶段的分片摘要。此检查只读日志、脚本和清单，无需 GPU 或权重，不执行任何远端任务。

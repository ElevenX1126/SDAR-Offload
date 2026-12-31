#!/bin/bash
# 示例：官方 sglang 0.5.23 → 打 sdar-offload.patch → 得到 overlay 目录。
# 只是示例脚本，仓库内从未在任何机器上运行过；运行前请自行检查路径。
#
# 用法：
#   bash apply_overlay.sh <官方 sglang 包目录> <输出目录>
#   例：bash apply_overlay.sh ~/sdar/runs/sglang-smoke-20261120-JCtBe3/.venv/lib/python3.12/site-packages/sglang ./overlay
# 结果：<输出目录>/sglang 为完整包副本；运行时把 <输出目录> 放到 PYTHONPATH 最前面即可遮蔽官方包。
set -euo pipefail

src=${1:?官方 sglang 包目录（.../site-packages/sglang）}
out=${2:?输出目录}
here=$(cd "$(dirname "$0")" && pwd)

test -f "$src/srt/layers/moe/paged_experts/executor.py" || { echo "不像 sglang 0.5.23 包目录：$src" >&2; exit 1; }
# 版本号写在 sglang/_version.py（wheel 安装时生成）
grep -q "0\.5\.23" "$src/_version.py" || { echo "需要 sglang 0.5.23" >&2; exit 1; }

# 1. 校验被修改的 15 个官方原文件与本补丁的基线一致
(cd "$(dirname "$src")" && shasum -a 256 -c "$here/SHA256SUMS.official-0.5.23")

# 2. 复制官方包（排除 __pycache__）
mkdir -p "$out"
test ! -e "$out/sglang" || { echo "$out/sglang 已存在" >&2; exit 1; }
rsync -a --exclude='__pycache__' "$src/" "$out/sglang/"

# 3. 打补丁（补丁路径为 a/sglang/... b/sglang/...，在 sglang 的父目录用 -p1）
(cd "$out" && patch -p1 --forward < "$here/sdar-offload.patch")

# 4. 校验 19 个正式文件
(cd "$out" && shasum -a 256 -c "$here/SHA256SUMS")
echo "overlay 就绪：$out/sglang（executor.py 应为 14bc6cea…）"

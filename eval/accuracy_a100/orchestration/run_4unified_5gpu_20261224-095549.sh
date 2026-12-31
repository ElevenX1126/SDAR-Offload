#!/bin/bash
set -euo pipefail
LOG="${A100_ROOT:-/path/to/sdar-a100}/analysis/run_4unified_5gpu_20261224-095549.log"
echo "$(date -Is) UNIFIED_5GPU_START" | tee -a "$LOG"
echo "$(date -Is) START ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-u1-w2-lam012-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-095549" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-u1-w2-lam012-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-095549" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-u1-w2-lam012-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-095549/summary.json"))["results"]; print("SCORE sdar-b4-u1-w2-lam012-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-095549: HE=%.2f MBPP=%.2f AVG=%.2f" % (s["humaneval"]["score"], s["mbpp"]["score"], (s["humaneval"]["score"]+s["mbpp"]["score"])/2))' | tee -a "$LOG"
echo "$(date -Is) START ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-u2-w2-lam011-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-095549" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-u2-w2-lam011-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-095549" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-u2-w2-lam011-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-095549/summary.json"))["results"]; print("SCORE sdar-b4-u2-w2-lam011-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-095549: HE=%.2f MBPP=%.2f AVG=%.2f" % (s["humaneval"]["score"], s["mbpp"]["score"], (s["humaneval"]["score"]+s["mbpp"]["score"])/2))' | tee -a "$LOG"
echo "$(date -Is) START ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-u3-w2-lam010-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-095549" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-u3-w2-lam010-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-095549" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-u3-w2-lam010-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-095549/summary.json"))["results"]; print("SCORE sdar-b4-u3-w2-lam010-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-095549: HE=%.2f MBPP=%.2f AVG=%.2f" % (s["humaneval"]["score"], s["mbpp"]["score"], (s["humaneval"]["score"]+s["mbpp"]["score"])/2))' | tee -a "$LOG"
echo "$(date -Is) START ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-u4-wnorm-w2-lam008-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-095549" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-u4-wnorm-w2-lam008-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-095549" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-u4-wnorm-w2-lam008-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-095549/summary.json"))["results"]; print("SCORE sdar-b4-u4-wnorm-w2-lam008-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-095549: HE=%.2f MBPP=%.2f AVG=%.2f" % (s["humaneval"]["score"], s["mbpp"]["score"], (s["humaneval"]["score"]+s["mbpp"]["score"])/2))' | tee -a "$LOG"
echo "$(date -Is) UNIFIED_5GPU_DONE" | tee -a "$LOG"

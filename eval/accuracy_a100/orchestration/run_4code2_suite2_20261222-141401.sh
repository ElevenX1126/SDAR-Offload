#!/bin/bash
set -euo pipefail
LOG="${A100_ROOT:-/path/to/sdar-a100}/analysis/run_4code2_suite2_20261222-141401.log"
echo "$(date -Is) SUITE2_START" | tee -a "$LOG"
echo "$(date -Is) START ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-n1-w2-t4018-ls651485-th085-32-pinned-code2-dsw-4gpu-20261222-141401" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-n1-w2-t4018-ls651485-th085-32-pinned-code2-dsw-4gpu-20261222-141401" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-n1-w2-t4018-ls651485-th085-32-pinned-code2-dsw-4gpu-20261222-141401/summary.json"))["results"]; print("SCORE sdar-b4-n1-w2-t4018-ls651485-th085-32-pinned-code2-dsw-4gpu-20261222-141401: HE=%.2f MBPP=%.2f AVG=%.2f" % (s["humaneval"]["score"], s["mbpp"]["score"], (s["humaneval"]["score"]+s["mbpp"]["score"])/2))' | tee -a "$LOG"
echo "$(date -Is) START ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-n2-w2-t4012-ls071509-th085-32-pinned-code2-dsw-4gpu-20261222-141401" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-n2-w2-t4012-ls071509-th085-32-pinned-code2-dsw-4gpu-20261222-141401" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-n2-w2-t4012-ls071509-th085-32-pinned-code2-dsw-4gpu-20261222-141401/summary.json"))["results"]; print("SCORE sdar-b4-n2-w2-t4012-ls071509-th085-32-pinned-code2-dsw-4gpu-20261222-141401: HE=%.2f MBPP=%.2f AVG=%.2f" % (s["humaneval"]["score"], s["mbpp"]["score"], (s["humaneval"]["score"]+s["mbpp"]["score"])/2))' | tee -a "$LOG"
echo "$(date -Is) START ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-n3-w2p5-t4018-ls071509-th085-32-pinned-code2-dsw-4gpu-20261222-141401" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-n3-w2p5-t4018-ls071509-th085-32-pinned-code2-dsw-4gpu-20261222-141401" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-n3-w2p5-t4018-ls071509-th085-32-pinned-code2-dsw-4gpu-20261222-141401/summary.json"))["results"]; print("SCORE sdar-b4-n3-w2p5-t4018-ls071509-th085-32-pinned-code2-dsw-4gpu-20261222-141401: HE=%.2f MBPP=%.2f AVG=%.2f" % (s["humaneval"]["score"], s["mbpp"]["score"], (s["humaneval"]["score"]+s["mbpp"]["score"])/2))' | tee -a "$LOG"
echo "$(date -Is) START ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-n4-w2-t4015-ls05071408-th085-32-pinned-code2-dsw-4gpu-20261222-141401" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-n4-w2-t4015-ls05071408-th085-32-pinned-code2-dsw-4gpu-20261222-141401" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-n4-w2-t4015-ls05071408-th085-32-pinned-code2-dsw-4gpu-20261222-141401/summary.json"))["results"]; print("SCORE sdar-b4-n4-w2-t4015-ls05071408-th085-32-pinned-code2-dsw-4gpu-20261222-141401: HE=%.2f MBPP=%.2f AVG=%.2f" % (s["humaneval"]["score"], s["mbpp"]["score"], (s["humaneval"]["score"]+s["mbpp"]["score"])/2))' | tee -a "$LOG"
echo "$(date -Is) SUITE2_DONE" | tee -a "$LOG"

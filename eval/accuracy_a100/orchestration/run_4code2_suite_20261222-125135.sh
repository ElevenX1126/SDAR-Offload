#!/bin/bash
set -euo pipefail
LOG="${A100_ROOT:-/path/to/sdar-a100}/analysis/run_4code2_suite_20261222-125135.log"
echo "$(date -Is) SUITE_START" | tee -a "$LOG"
echo "$(date -Is) START ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-t8w3lam010-t4lam020-th085-32-pinned-code2-dsw-4gpu-20261222-125135" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-t8w3lam010-t4lam020-th085-32-pinned-code2-dsw-4gpu-20261222-125135" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-t8w3lam010-t4lam020-th085-32-pinned-code2-dsw-4gpu-20261222-125135/summary.json"))["results"]; print("SCORE sdar-b4-t8w3lam010-t4lam020-th085-32-pinned-code2-dsw-4gpu-20261222-125135: HE=%.2f MBPP=%.2f AVG=%.2f" % (s["humaneval"]["score"], s["mbpp"]["score"], (s["humaneval"]["score"]+s["mbpp"]["score"])/2))' | tee -a "$LOG"
echo "$(date -Is) START ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-cw3-lam010-ls081410-th085-32-pinned-code2-dsw-4gpu-20261222-125135" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-cw3-lam010-ls081410-th085-32-pinned-code2-dsw-4gpu-20261222-125135" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-cw3-lam010-ls081410-th085-32-pinned-code2-dsw-4gpu-20261222-125135/summary.json"))["results"]; print("SCORE sdar-b4-cw3-lam010-ls081410-th085-32-pinned-code2-dsw-4gpu-20261222-125135: HE=%.2f MBPP=%.2f AVG=%.2f" % (s["humaneval"]["score"], s["mbpp"]["score"], (s["humaneval"]["score"]+s["mbpp"]["score"])/2))' | tee -a "$LOG"
echo "$(date -Is) START ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-t8w3lam010-t4lam020-ls081610-th085-32-pinned-code2-dsw-4gpu-20261222-125135" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-t8w3lam010-t4lam020-ls081610-th085-32-pinned-code2-dsw-4gpu-20261222-125135" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-t8w3lam010-t4lam020-ls081610-th085-32-pinned-code2-dsw-4gpu-20261222-125135/summary.json"))["results"]; print("SCORE sdar-b4-t8w3lam010-t4lam020-ls081610-th085-32-pinned-code2-dsw-4gpu-20261222-125135: HE=%.2f MBPP=%.2f AVG=%.2f" % (s["humaneval"]["score"], s["mbpp"]["score"], (s["humaneval"]["score"]+s["mbpp"]["score"])/2))' | tee -a "$LOG"
echo "$(date -Is) START ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-t8w2lam010-t4lam018-ls071509-th085-32-pinned-code2-dsw-4gpu-20261222-125135" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-t8w2lam010-t4lam018-ls071509-th085-32-pinned-code2-dsw-4gpu-20261222-125135" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-t8w2lam010-t4lam018-ls071509-th085-32-pinned-code2-dsw-4gpu-20261222-125135/summary.json"))["results"]; print("SCORE sdar-b4-t8w2lam010-t4lam018-ls071509-th085-32-pinned-code2-dsw-4gpu-20261222-125135: HE=%.2f MBPP=%.2f AVG=%.2f" % (s["humaneval"]["score"], s["mbpp"]["score"], (s["humaneval"]["score"]+s["mbpp"]["score"])/2))' | tee -a "$LOG"
echo "$(date -Is) SUITE_DONE" | tee -a "$LOG"

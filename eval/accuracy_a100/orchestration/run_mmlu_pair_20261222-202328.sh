#!/bin/bash
set -euo pipefail
LOG="${A100_ROOT:-/path/to/sdar-a100}/analysis/run_mmlu_pair_20261222-202328.log"
echo "$(date -Is) MMLU_PAIR_START" | tee -a "$LOG"
echo "$(date -Is) START ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-g4-w2-t4018-ls071509-th085-32-pinned-mmlu-dsw-4gpu-20261222-202328" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-g4-w2-t4018-ls071509-th085-32-pinned-mmlu-dsw-4gpu-20261222-202328" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-g4-w2-t4018-ls071509-th085-32-pinned-mmlu-dsw-4gpu-20261222-202328/summary.json"))["results"]["mmlu"]; print("SCORE sdar-b4-g4-w2-t4018-ls071509-th085-32-pinned-mmlu-dsw-4gpu-20261222-202328: MMLU=%.2f (n=%d, ls=%d)" % (s["score"], s["requests"], s["length_stops"]))' | tee -a "$LOG"
echo "$(date -Is) START ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-cw3-lam010-th085-32-pinned-mmlu-dsw-4gpu-20261222-202328" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-cw3-lam010-th085-32-pinned-mmlu-dsw-4gpu-20261222-202328" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-cw3-lam010-th085-32-pinned-mmlu-dsw-4gpu-20261222-202328/summary.json"))["results"]["mmlu"]; print("SCORE sdar-b4-cw3-lam010-th085-32-pinned-mmlu-dsw-4gpu-20261222-202328: MMLU=%.2f (n=%d, ls=%d)" % (s["score"], s["requests"], s["length_stops"]))' | tee -a "$LOG"
echo "$(date -Is) MMLU_PAIR_DONE" | tee -a "$LOG"

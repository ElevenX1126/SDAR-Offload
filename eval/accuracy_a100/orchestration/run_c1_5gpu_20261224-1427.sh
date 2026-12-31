#!/bin/bash
set -euo pipefail
LOG="${A100_ROOT:-/path/to/sdar-a100}/analysis/run_c1_5gpu_20261224-1427.log"
echo "$(date -Is) START c1-xstep-t8070-t4180-ls015 ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-c1-xstep-t8070-t4180-ls015-th085-32-pinned-code2-dsw-5gpu-20261224-1427" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-c1-xstep-t8070-t4180-ls015-th085-32-pinned-code2-dsw-5gpu-20261224-1427" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-c1-xstep-t8070-t4180-ls015-th085-32-pinned-code2-dsw-5gpu-20261224-1427/summary.json"))["results"]; he=s["humaneval"]; mb=s["mbpp"]; print("SCORE c1-xstep-t8070-t4180-ls015: HE=%.2f (ls=%d) MBPP=%.2f (ls=%d) AVG=%.2f" % (he["score"], he["length_stops"], mb["score"], mb["length_stops"], (he["score"]+mb["score"])/2))' | tee -a "$LOG"
rm -rf /dev/shm/sdar-b4-c1-xstep-t8070-t4180-ls015-* || true
echo "$(date -Is) C1_5GPU_DONE" | tee -a "$LOG"

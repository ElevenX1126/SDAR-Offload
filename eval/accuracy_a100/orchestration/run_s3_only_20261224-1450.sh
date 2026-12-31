#!/bin/bash
set -euo pipefail
LOG="${A100_ROOT:-/path/to/sdar-a100}/analysis/run_3step2x2_5gpu_20261224-1450.log"
d3="${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-s3-step-t8065-t4180-th085-32-pinned-code2-dsw-5gpu-20261224-1450"
echo "$(date -Is) START s3-step-t8065-t4180 $d3" | tee -a "$LOG"
(cd "$d3" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("'"$d3"'/summary.json"))["results"]; he=s["humaneval"]; mb=s["mbpp"]; print("SCORE s3-step-t8065-t4180: HE=%.2f (ls=%d) MBPP=%.2f (ls=%d) AVG=%.2f" % (he["score"], he["length_stops"], mb["score"], mb["length_stops"], (he["score"]+mb["score"])/2))' | tee -a "$LOG"
rm -rf /dev/shm/sdar-b4-s3-step-t8065-t4180-* || true
echo "$(date -Is) STEP2X2_5GPU_DONE" | tee -a "$LOG"

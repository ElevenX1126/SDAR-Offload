#!/bin/bash
set -euo pipefail
LOG="${A100_ROOT:-/path/to/sdar-a100}/analysis/run_3minimal_5gpu_20261224-1309.log"
echo "$(date -Is) MINIMAL3_5GPU_START" | tee -a "$LOG"
echo "$(date -Is) START b1-row-w3n ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-b1-row-w3n-th085-32-pinned-code2-dsw-5gpu-20261224-1309" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-b1-row-w3n-th085-32-pinned-code2-dsw-5gpu-20261224-1309" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-b1-row-w3n-th085-32-pinned-code2-dsw-5gpu-20261224-1309/summary.json"))["results"]; he=s["humaneval"]; mb=s["mbpp"]; print("SCORE b1-row-w3n: HE=%.2f (ls=%d) MBPP=%.2f (ls=%d) AVG=%.2f" % (he["score"], he["length_stops"], mb["score"], mb["length_stops"], (he["score"]+mb["score"])/2))' | tee -a "$LOG"
rm -rf /dev/shm/sdar-b4-b1-row-w3n-* || true
echo "$(date -Is) START b2-step-t8080-t4200 ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-b2-step-t8080-t4200-th085-32-pinned-code2-dsw-5gpu-20261224-1309" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-b2-step-t8080-t4200-th085-32-pinned-code2-dsw-5gpu-20261224-1309" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-b2-step-t8080-t4200-th085-32-pinned-code2-dsw-5gpu-20261224-1309/summary.json"))["results"]; he=s["humaneval"]; mb=s["mbpp"]; print("SCORE b2-step-t8080-t4200: HE=%.2f (ls=%d) MBPP=%.2f (ls=%d) AVG=%.2f" % (he["score"], he["length_stops"], mb["score"], mb["length_stops"], (he["score"]+mb["score"])/2))' | tee -a "$LOG"
rm -rf /dev/shm/sdar-b4-b2-step-t8080-t4200-* || true
echo "$(date -Is) START b3-sym2-t8065-t4180-ls7515 ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-b3-sym2-t8065-t4180-ls7515-th085-32-pinned-code2-dsw-5gpu-20261224-1309" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-b3-sym2-t8065-t4180-ls7515-th085-32-pinned-code2-dsw-5gpu-20261224-1309" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-b3-sym2-t8065-t4180-ls7515-th085-32-pinned-code2-dsw-5gpu-20261224-1309/summary.json"))["results"]; he=s["humaneval"]; mb=s["mbpp"]; print("SCORE b3-sym2-t8065-t4180-ls7515: HE=%.2f (ls=%d) MBPP=%.2f (ls=%d) AVG=%.2f" % (he["score"], he["length_stops"], mb["score"], mb["length_stops"], (he["score"]+mb["score"])/2))' | tee -a "$LOG"
rm -rf /dev/shm/sdar-b4-b3-sym2-t8065-t4180-ls7515-* || true
echo "$(date -Is) MINIMAL3_5GPU_DONE" | tee -a "$LOG"

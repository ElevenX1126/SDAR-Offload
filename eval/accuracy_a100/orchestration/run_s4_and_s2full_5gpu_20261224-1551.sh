#!/bin/bash
set -euo pipefail
LOG="${A100_ROOT:-/path/to/sdar-a100}/analysis/run_s4_and_s2full_5gpu_20261224-1551.log"
echo "$(date -Is) S4_AND_S2FULL_5GPU_START" | tee -a "$LOG"
echo "$(date -Is) START s4-step-t8070-t4200-code2 ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-s4-step-t8070-t4200-code2-th085-32-pinned-dsw-5gpu-20261224-1551" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-s4-step-t8070-t4200-code2-th085-32-pinned-dsw-5gpu-20261224-1551" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; r=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-s4-step-t8070-t4200-code2-th085-32-pinned-dsw-5gpu-20261224-1551/summary.json"))["results"]; parts=["%s=%.2f(ls=%d)" % (k, v["score"], v["length_stops"]) for k, v in r.items()]; print("SCORE s4-step-t8070-t4200-code2: " + " ".join(parts))' | tee -a "$LOG"
rm -rf /dev/shm/sdar-b4-s4-step-t8070-t4200-code2-* || true
echo "$(date -Is) START s2-step-t8070-t4180-3bench ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-s2-step-t8070-t4180-3bench-th085-32-pinned-dsw-5gpu-20261224-1551" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-s2-step-t8070-t4180-3bench-th085-32-pinned-dsw-5gpu-20261224-1551" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; r=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-s2-step-t8070-t4180-3bench-th085-32-pinned-dsw-5gpu-20261224-1551/summary.json"))["results"]; parts=["%s=%.2f(ls=%d)" % (k, v["score"], v["length_stops"]) for k, v in r.items()]; print("SCORE s2-step-t8070-t4180-3bench: " + " ".join(parts))' | tee -a "$LOG"
rm -rf /dev/shm/sdar-b4-s2-step-t8070-t4180-3bench-* || true
echo "$(date -Is) START s2-step-t8070-t4180-mmlu ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-s2-step-t8070-t4180-mmlu-th085-32-pinned-dsw-5gpu-20261224-1551" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-s2-step-t8070-t4180-mmlu-th085-32-pinned-dsw-5gpu-20261224-1551" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; r=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-s2-step-t8070-t4180-mmlu-th085-32-pinned-dsw-5gpu-20261224-1551/summary.json"))["results"]; parts=["%s=%.2f(ls=%d)" % (k, v["score"], v["length_stops"]) for k, v in r.items()]; print("SCORE s2-step-t8070-t4180-mmlu: " + " ".join(parts))' | tee -a "$LOG"
rm -rf /dev/shm/sdar-b4-s2-step-t8070-t4180-mmlu-* || true
echo "$(date -Is) S4_AND_S2FULL_5GPU_DONE" | tee -a "$LOG"

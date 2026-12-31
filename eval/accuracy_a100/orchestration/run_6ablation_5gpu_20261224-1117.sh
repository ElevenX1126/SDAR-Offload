#!/bin/bash
set -euo pipefail
LOG="${A100_ROOT:-/path/to/sdar-a100}/analysis/run_6ablation_5gpu_20261224-1117.log"
echo "$(date -Is) ABLATION6_5GPU_START" | tee -a "$LOG"
echo "$(date -Is) START a4-g4now-t8065-t4180-ls071509 ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-a4-g4now-t8065-t4180-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-1117" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-a4-g4now-t8065-t4180-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-1117" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-a4-g4now-t8065-t4180-ls071509-th085-32-pinned-code2-dsw-5gpu-20261224-1117/summary.json"))["results"]; he=s["humaneval"]; mb=s["mbpp"]; print("SCORE a4-g4now-t8065-t4180-ls071509: HE=%.2f (ls=%d) MBPP=%.2f (ls=%d) AVG=%.2f" % (he["score"], he["length_stops"], mb["score"], mb["length_stops"], (he["score"]+mb["score"])/2))' | tee -a "$LOG"
rm -rf /dev/shm/sdar-b4-a4-g4now-t8065-t4180-ls071509-* || true
echo "$(date -Is) START a3-steplayer-t8070-t4150-ls061208 ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-a3-steplayer-t8070-t4150-ls061208-th085-32-pinned-code2-dsw-5gpu-20261224-1117" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-a3-steplayer-t8070-t4150-ls061208-th085-32-pinned-code2-dsw-5gpu-20261224-1117" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-a3-steplayer-t8070-t4150-ls061208-th085-32-pinned-code2-dsw-5gpu-20261224-1117/summary.json"))["results"]; he=s["humaneval"]; mb=s["mbpp"]; print("SCORE a3-steplayer-t8070-t4150-ls061208: HE=%.2f (ls=%d) MBPP=%.2f (ls=%d) AVG=%.2f" % (he["score"], he["length_stops"], mb["score"], mb["length_stops"], (he["score"]+mb["score"])/2))' | tee -a "$LOG"
rm -rf /dev/shm/sdar-b4-a3-steplayer-t8070-t4150-ls061208-* || true
echo "$(date -Is) START a3w-steplayerrow-t8070-t4150-ls061208-w2n ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-a3w-steplayerrow-t8070-t4150-ls061208-w2n-th085-32-pinned-code2-dsw-5gpu-20261224-1117" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-a3w-steplayerrow-t8070-t4150-ls061208-w2n-th085-32-pinned-code2-dsw-5gpu-20261224-1117" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-a3w-steplayerrow-t8070-t4150-ls061208-w2n-th085-32-pinned-code2-dsw-5gpu-20261224-1117/summary.json"))["results"]; he=s["humaneval"]; mb=s["mbpp"]; print("SCORE a3w-steplayerrow-t8070-t4150-ls061208-w2n: HE=%.2f (ls=%d) MBPP=%.2f (ls=%d) AVG=%.2f" % (he["score"], he["length_stops"], mb["score"], mb["length_stops"], (he["score"]+mb["score"])/2))' | tee -a "$LOG"
rm -rf /dev/shm/sdar-b4-a3w-steplayerrow-t8070-t4150-ls061208-w2n-* || true
echo "$(date -Is) START a2-step-t8070-t4150 ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-a2-step-t8070-t4150-th085-32-pinned-code2-dsw-5gpu-20261224-1117" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-a2-step-t8070-t4150-th085-32-pinned-code2-dsw-5gpu-20261224-1117" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-a2-step-t8070-t4150-th085-32-pinned-code2-dsw-5gpu-20261224-1117/summary.json"))["results"]; he=s["humaneval"]; mb=s["mbpp"]; print("SCORE a2-step-t8070-t4150: HE=%.2f (ls=%d) MBPP=%.2f (ls=%d) AVG=%.2f" % (he["score"], he["length_stops"], mb["score"], mb["length_stops"], (he["score"]+mb["score"])/2))' | tee -a "$LOG"
rm -rf /dev/shm/sdar-b4-a2-step-t8070-t4150-* || true
echo "$(date -Is) START a1-layer-ls061208 ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-a1-layer-ls061208-th085-32-pinned-code2-dsw-5gpu-20261224-1117" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-a1-layer-ls061208-th085-32-pinned-code2-dsw-5gpu-20261224-1117" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-a1-layer-ls061208-th085-32-pinned-code2-dsw-5gpu-20261224-1117/summary.json"))["results"]; he=s["humaneval"]; mb=s["mbpp"]; print("SCORE a1-layer-ls061208: HE=%.2f (ls=%d) MBPP=%.2f (ls=%d) AVG=%.2f" % (he["score"], he["length_stops"], mb["score"], mb["length_stops"], (he["score"]+mb["score"])/2))' | tee -a "$LOG"
rm -rf /dev/shm/sdar-b4-a1-layer-ls061208-* || true
echo "$(date -Is) START a6-row-w2n ${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-a6-row-w2n-th085-32-pinned-code2-dsw-5gpu-20261224-1117" | tee -a "$LOG"
(cd "${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-a6-row-w2n-th085-32-pinned-code2-dsw-5gpu-20261224-1117" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-a6-row-w2n-th085-32-pinned-code2-dsw-5gpu-20261224-1117/summary.json"))["results"]; he=s["humaneval"]; mb=s["mbpp"]; print("SCORE a6-row-w2n: HE=%.2f (ls=%d) MBPP=%.2f (ls=%d) AVG=%.2f" % (he["score"], he["length_stops"], mb["score"], mb["length_stops"], (he["score"]+mb["score"])/2))' | tee -a "$LOG"
rm -rf /dev/shm/sdar-b4-a6-row-w2n-* || true
echo "$(date -Is) ABLATION6_5GPU_DONE" | tee -a "$LOG"

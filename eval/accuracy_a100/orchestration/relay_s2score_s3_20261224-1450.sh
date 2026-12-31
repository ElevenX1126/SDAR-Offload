#!/bin/bash
set -euo pipefail
LOG="${A100_ROOT:-/path/to/sdar-a100}/analysis/run_3step2x2_5gpu_20261224-1450.log"
d2="${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-s2-step-t8070-t4180-th085-32-pinned-code2-dsw-5gpu-20261224-1450"
d3="${A100_ROOT:-/path/to/sdar-a100}/runs/sdar-b4-s3-step-t8065-t4180-th085-32-pinned-code2-dsw-5gpu-20261224-1450"
project=${A100_ROOT:-/path/to/sdar-a100}
runtime=$project/project/setup/runtime.sh
score=$project/envs/score/bin/python
config=$project/project/eval_sdar30b_lmdeploy_baseline_draft.py

echo "$(date -Is) RELAY_WAITING_S2" | tee -a "$LOG"
while [ ! -f "$d2/run.exit" ]; do
    sleep 5
done
echo "$(date -Is) S2_WORKERS_DONE (run.exit=$(cat "$d2/run.exit"))" | tee -a "$LOG"

# Verify 4 healthy workers exited 0
for g in 0 1 3 4; do
    test "$(cat "$d2/gpu$g.exit")" -eq 0
done

# Remove failed empty gpu2 dir if it confuses scorer? Check if gpu2 has only metadata.json
# Actually score_sdar.py reads gpu*/records or predictions; let's check and run score_sdar.py
date -Is > "$d2/generation-finished"
(
    cd "$project/upstream/evaluation/opencompass"
    env -u LD_LIBRARY_PATH -u LD_PRELOAD -u PYTHONHOME \
        CUDA_VISIBLE_DEVICES="" PYTHONPATH=$project/project:$project/upstream/evaluation/opencompass:$project/human-eval:$d2 \
        bash "$runtime" "$score" "$d2/score_sdar.py" full "$d2" "$config" > "$d2/score-full.log" 2>&1
)
date -Is > "$d2/scoring-finished"
python3 -c 'import json; s=json.load(open("'"$d2"'/summary.json"))["results"]; he=s["humaneval"]; mb=s["mbpp"]; print("SCORE s2-step-t8070-t4180: HE=%.2f (ls=%d) MBPP=%.2f (ls=%d) AVG=%.2f" % (he["score"], he["length_stops"], mb["score"], mb["length_stops"], (he["score"]+mb["score"])/2))' | tee -a "$LOG"
rm -rf /dev/shm/sdar-b4-s2-step-t8070-t4180-* || true

echo "$(date -Is) START s3-step-t8065-t4180 $d3" | tee -a "$LOG"
(cd "$d3" && bash launch.sh > launch.log 2>&1)
python3 -c 'import json; s=json.load(open("'"$d3"'/summary.json"))["results"]; he=s["humaneval"]; mb=s["mbpp"]; print("SCORE s3-step-t8065-t4180: HE=%.2f (ls=%d) MBPP=%.2f (ls=%d) AVG=%.2f" % (he["score"], he["length_stops"], mb["score"], mb["length_stops"], (he["score"]+mb["score"])/2))' | tee -a "$LOG"
rm -rf /dev/shm/sdar-b4-s3-step-t8065-t4180-* || true
echo "$(date -Is) STEP2X2_5GPU_DONE" | tee -a "$LOG"

#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
run=$PWD
project=${A100_ROOT:-/path/to/sdar-a100}
model=SDAR-30B-A3B-Chat
src=$project/models/$model
integration=$project/project/integrations/sglang_ssd
runtime=$project/project/setup/runtime.sh
infer=$project/envs/sglang/bin/python
score=$project/envs/score/bin/python
config=$project/project/eval_sdar30b_lmdeploy_baseline_draft.py
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1 COMPASS_DATA_CACHE=$project/datasets
export NLTK_DATA=$project/datasets/nltk_data
unset SDAR_BOUNDARY_SWAP_DENOISE SDAR_BOUNDARY_SWAP_ALPHA SDAR_BOUNDARY_SWAP_CAP SDAR_BOUNDARY_SWAP_UNDO
unset SDAR_SWAP_DRYRUN SDAR_SWAP_LOG SDAR_SWAP_TIMING
export SDAR_BOUNDARY_SWAP=lam SDAR_BOUNDARY_SWAP_IMPL=greedy
export SDAR_BOUNDARY_SWAP_LAMBDA=0.007 SDAR_BOUNDARY_SWAP_LAMBDA_T4=0.018 SDAR_TRACE_ROUTES=0
export SDAR_LAMBDA_COMMIT_EXACT=0 SDAR_LAMBDA_COMMIT_WEIGHT=1.0
export SDAR_LAMBDA_WEIGHT_NSUM=1
export SDAR_LAYER_LAMBDA_SCALE=""

trap 'echo "$?" > "$run/run.exit"' EXIT
test -s "$run/assets-ready"
test -s "$run/scorer-preflight.json"
test -s "$run/manifest-summary.json"
sha256sum -c source-sha256.txt > runtime-sha256.log
nvidia-smi --query-gpu=index,name,uuid,memory.total --format=csv,noheader > "$run/gpus.csv"
expected_gpus=$("$infer" -c 'import json; print(json.load(open("frozen.json"))["workers"])')
mapfile -t gpus < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
test "${#gpus[@]}" -eq "$expected_gpus"
test "$(grep -c 'A100-SXM4-80GB' "$run/gpus.csv")" -eq "$expected_gpus"
df -h /dev/shm > "$run/storage.log"
head -8 /proc/meminfo >> "$run/storage.log"
ulimit -l >> "$run/storage.log"

hot=$(mktemp -d /dev/shm/sdar-b4-s2-step-t8070-t4180-XXXXXX)
hot_model="/dev/shm/sdar-a100/models/$model"
"$infer" "$run/stage_hot.py" "$run/b4-upstream.json" "$src" "$hot_model" > "$run/model-stage.log" 2>&1
queue=$hot/work.sqlite3
"$infer" - "$run/manifest.json" "$queue" <<'PY'
import json
import sqlite3
import sys
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
with sqlite3.connect(sys.argv[2]) as db:
    db.execute("CREATE TABLE pending (priority INTEGER PRIMARY KEY, item_id TEXT UNIQUE, worker INTEGER)")
    db.executemany("INSERT INTO pending (priority, item_id) VALUES (?, ?)", [
        (i, row["item_id"]) for i, row in enumerate(manifest["items"])
    ])
PY

worker() {
    local index=$1 code=0
    CUDA_VISIBLE_DEVICES=${gpus[index]} \
        PYTHONPATH=$run/overlay:$integration:$integration/benchmark:$run \
        bash "$runtime" "$infer" "$run/run_sdar.py" "$run" "$hot_model" "$queue" "$index" \
        > "$run/gpu$index.log" 2>&1 || code=$?
    echo "$code" > "$run/gpu$index.exit"
    return "$code"
}

score_run() (
    local phase=$1
    cd "$project/upstream/evaluation/opencompass"
    env -u LD_LIBRARY_PATH -u LD_PRELOAD -u PYTHONHOME \
        CUDA_VISIBLE_DEVICES="" PYTHONPATH=$project/project:$project/upstream/evaluation/opencompass:$project/human-eval:$run \
        bash "$runtime" "$score" "$run/score_sdar.py" "$phase" "$run" "$config" > "$run/score-$phase.log" 2>&1
)

pids=()
for gpu in "${!gpus[@]}"; do
    worker "$gpu" &
    pids+=("$!")
done
echo "$(date -Is) $expected_gpus workers started full evaluation"

status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
test "$status" -eq 0
date -Is > "$run/generation-finished"
score_run full
date -Is > "$run/scoring-finished"
echo "$(date -Is) Both code benchmarks scored"

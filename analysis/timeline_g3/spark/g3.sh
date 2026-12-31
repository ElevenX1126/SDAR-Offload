#!/usr/bin/env bash
# Deploy into a fresh sibling of the original Spark Stage-1 directory, or point
# G3_ROOT at the prepared Dec 30 MoE Graph run. No All-In overlay is used.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "${G3_ROOT:-$here}"
case "${1:-}" in
  prepare)
    for name in overlay entry packs code-base.sha256 ids_8cat.txt id1.txt manifest_{64,128}.json reference_{64,128}.json; do
      if [[ -e "$name" || -L "$name" ]]; then echo "Exists: $name" >&2; exit 1; fi
    done
    [[ "$PWD" == "$here" ]]
    for step in init patch_timeline patch_graph patch_pairs; do python3 -B "$step.py"; done
    ;;
  check) ;;
  ar|s2)
    [[ $# == 3 && "$3" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]
    [[ "$2" == short || "$2" == bench || "$2" == 80 ]]
    ;;
  *) echo "g3.sh prepare | check | {ar|s2} {short|bench|80} NEW_RUN_NAME" >&2; exit 2 ;;
esac
sha256sum -c "$here/g3-runtime.sha256" --quiet
[[ ! -e overlay/gb10_bf16_ops.py && ! -L overlay/gb10_bf16_ops.py ]]
if [[ "$1" == check || "$1" == prepare ]]; then echo 'G3 source checks passed'; exit 0; fi
unset SDAR_PAIR_MODES SDAR_URING_DEPTH SDAR_URING_POOL SDAR_HIT_FIRST_MIN_T SDAR_HIT_FIRST_MIN_HITS SDAR_HIT_FIRST_MIN_LOADS
export SDAR_GB10_GEMV=0 SDAR_GB10_MOE=0 SDAR_MOE_LOCAL=3
for file in "$3" "$3.log" "$3.exit"; do
  if [[ -e "$file" || -L "$file" ]]; then echo "Exists: $file" >&2; exit 1; fi
done
if [[ "$2" != 80 ]]; then exec bash run.sh "$1" 3 "$2" "$3"; fi
RUN=$PWD
BASE=$(realpath ../..)
export CUDA_HOME=/usr/local/cuda TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
export PATH="$BASE/runtime/bin:$CUDA_HOME/bin:$PATH"
export TRITON_CACHE_DIR="$BASE/triton-cache" FLASHINFER_WORKSPACE_BASE="$BASE/flashinfer"
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export EXPERT_BENCH_DEVICE_STAT=/sys/class/block/nvme0n1/stat
export PYTHONPATH="$RUN/overlay:$RUN/entry:$BASE/experiment:$BASE/common"
export SDAR_BF16_PACK_ROOT="$RUN/packs"
export SGLANG_SSD_EXPERT_OFFLOAD=1 SDAR_SSD_O_DIRECT=1 SGLANG_EXPERT_READ_DEPTH=4
export SDAR_URING_SQPOLL_MS=0 SDAR_URING_SPLIT_MODE=adaptive
export SDAR_HIT_FIRST_MODE=overlap SDAR_DECODE_CUDA_GRAPH=breakable
unset SDAR_BOUNDARY_SWAP_ALPHA SDAR_BOUNDARY_SWAP_CAP SDAR_SWAP_DRYRUN SDAR_SWAP_LOG SDAR_OPT5A_DEBUG
arm=$1
out="$RUN/$3"
export SDAR_TL=0 SDAR_TRACE_ROUTES=0
model=ar
if [[ $arm == s2 ]]; then
    model=b4
    export SDAR_BOUNDARY_SWAP=lam SDAR_BOUNDARY_SWAP_IMPL=greedy SDAR_BOUNDARY_SWAP_DENOISE=1
    export SDAR_LAMBDA_COMMIT_EXACT=0 SDAR_DLLM_THRESHOLD=0.85
    export SDAR_BOUNDARY_SWAP_LAMBDA=0.007 SDAR_BOUNDARY_SWAP_LAMBDA_T4=0.018
    export SDAR_LAMBDA_COMMIT_WEIGHT=1.0 SDAR_LAYER_LAMBDA_SCALE=""
else
    unset SDAR_BOUNDARY_SWAP SDAR_BOUNDARY_SWAP_IMPL SDAR_BOUNDARY_SWAP_DENOISE
    unset SDAR_BOUNDARY_SWAP_LAMBDA SDAR_BOUNDARY_SWAP_LAMBDA_T4 SDAR_LAMBDA_COMMIT_EXACT
    unset SDAR_LAMBDA_COMMIT_WEIGHT SDAR_LAYER_LAMBDA_SCALE SDAR_DLLM_THRESHOLD
fi
ref="$RUN/../mtbench80-bf16-opt-20261229"
for file in manifest_256.json reference_256.json ids.txt; do test -r "$ref/$file"; done
trap 'echo "$?" > "$out.exit"' EXIT
"$BASE/runtime/bin/python" "$RUN/entry/run_fixed.py" "$model" "$ref/manifest_256.json" \
    "$ref/reference_256.json" "$out" "$ref/ids.txt" 4 > "$out.log" 2>&1
python3 -B "$here/check80.py" "$out" "$ref/$arm" "$arm"

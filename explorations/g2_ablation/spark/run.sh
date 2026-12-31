#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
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
mode=$2
testtype=$3
name=$4
export SDAR_MOE_LOCAL="$mode" SDAR_TL=0 SDAR_TRACE_ROUTES=0
out="$RUN/$name"
test ! -e "$out"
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
limit=64
ids=id1.txt
pre=()
case "$testtype" in
    timeline)
       export SDAR_TL=1
       pre=(nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --output="$out" --export=sqlite)
       ;;
    verify) export SDAR_TRACE_ROUTES=1;;
    compare) export SDAR_PAIR_MODES=0123; limit=128; ids=ids_8cat.txt;;
    compare64) export SDAR_PAIR_MODES=0123 SDAR_TRACE_ROUTES=1;;
    bench) limit=128; ids=ids_8cat.txt;;
    short) ;;
    *) exit 2;;
esac
echo "$(date -Is) start $arm $mode $testtype $name"
trap 'echo "$?" > "$out.exit"' EXIT
"${pre[@]}" "$BASE/runtime/bin/python" "$RUN/entry/run_fixed.py" "$model" "$RUN/manifest_${limit}.json" "$RUN/reference_${limit}.json" "$out" "$RUN/$ids" 4 > "$out.log" 2>&1
echo "$(date -Is) done $name"

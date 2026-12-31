#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=$PWD
base=${SDAR_ROOT:-/path/to/sdar-workspace}
g3=$base/runs/bf16-moe-graph-20261230
prev80=$base/runs/mtbench80-bf16-opt-20261229

# Reuse exact 12/24 & 12/29 80-item manifest, reference and ids
for f in manifest_256.json reference_256.json ids.txt; do
    cp -f "$prev80/$f" "$out/$f"
done

export CUDA_HOME=/usr/local/cuda TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
export PATH="$base/runtime/bin:$CUDA_HOME/bin:$PATH"
export TRITON_CACHE_DIR="$base/triton-cache" FLASHINFER_WORKSPACE_BASE="$base/flashinfer"
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export EXPERT_BENCH_DEVICE_STAT=/sys/class/block/nvme0n1/stat
export PYTHONPATH="$g3/overlay:$g3/entry:$base/experiment:$base/common"
export SDAR_BF16_PACK_ROOT="$g3/packs"
export SGLANG_SSD_EXPERT_OFFLOAD=1 SDAR_SSD_O_DIRECT=1 SGLANG_EXPERT_READ_DEPTH=4
export SDAR_URING_SQPOLL_MS=0 SDAR_URING_SPLIT_MODE=adaptive
export SDAR_HIT_FIRST_MODE=overlap
export SDAR_DECODE_CUDA_GRAPH=breakable
export SDAR_MOE_LOCAL=3
export SDAR_TL=0
export SDAR_TRACE_ROUTES=0
unset SDAR_GB10_GEMV SDAR_GB10_MOE
unset SDAR_PAIR_MODES SDAR_BOUNDARY_SWAP_ALPHA SDAR_BOUNDARY_SWAP_CAP SDAR_SWAP_DRYRUN SDAR_SWAP_LOG SDAR_OPT5A_DEBUG

trap 'printf "%s\n" "$?" > "$out/run.exit"' EXIT

cached_kb() { awk '/^Cached:/{print $2}' /proc/meminfo; }

# Record exact sha256 manifest of pure G3 code before run
sha256sum  "$g3/overlay/bf16_uring_store.py"  "$g3/overlay/_uring_reader_v3.so"  "$g3/overlay/sglang/srt/layers/moe/paged_experts/_opt5a_route.so"  "$g3/overlay/sglang/srt/layers/moe/paged_experts/local_moe.py"  "$g3/overlay/sglang/srt/layers/moe/paged_experts/executor.py"  "$g3/overlay/sglang/srt/layers/moe/paged_experts/runners.py"  "$g3/overlay/sglang/srt/layers/moe/paged_experts/method.py"  "$g3/overlay/sglang/srt/layers/moe/paged_experts/ssd_benchmark.py"  "$g3/overlay/sglang/srt/model_executor/runner_backend/breakable_cuda_graph_backend.py"  "$g3/overlay/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py"  "$g3/overlay/sglang/srt/dllm/config.py"  "$g3/entry/benchmark.py" > "$out/code_manifest.sha256"

run_sdar_arm() {
    local name=$1 lam8=$2 lam4=$3 cw=$4 lscale=$5 code=0 before after
    export SDAR_BOUNDARY_SWAP=lam SDAR_BOUNDARY_SWAP_IMPL=greedy SDAR_BOUNDARY_SWAP_DENOISE=1
    export SDAR_LAMBDA_COMMIT_EXACT=0 SDAR_DLLM_THRESHOLD=0.85
    export SDAR_BOUNDARY_SWAP_LAMBDA="$lam8"
    export SDAR_BOUNDARY_SWAP_LAMBDA_T4="$lam4"
    export SDAR_LAMBDA_COMMIT_WEIGHT="$cw"
    export SDAR_LAYER_LAMBDA_SCALE="$lscale"
    rm -rf "$out/$name"
    before=$(cached_kb)
    echo "$(date -Is) START $name model=b4 pure_g3=1 local=$SDAR_MOE_LOCAL th=0.85 lam8=$lam8 lam4=$lam4 cw=$cw lscale=$lscale hf=$SDAR_HIT_FIRST_MODE cg=$SDAR_DECODE_CUDA_GRAPH cached_kb=$before"
    "$base/runtime/bin/python" "$g3/entry/run_fixed.py" b4 "$out/manifest_256.json"  "$out/reference_256.json" "$out/$name" "$out/ids.txt" 4 > "$out/$name.log" 2>&1 || code=$?
    after=$(cached_kb)
    printf '%s\n' "$code" > "$out/$name.exit"
    echo "$(date -Is) FINISH $name exit=$code cached_kb=$after delta_kb=$((after-before))"
    test "$code" -eq 0
}

run_ar_arm() {
    local name=$1 code=0 before after
    unset SDAR_BOUNDARY_SWAP SDAR_BOUNDARY_SWAP_IMPL SDAR_BOUNDARY_SWAP_DENOISE
    unset SDAR_BOUNDARY_SWAP_LAMBDA SDAR_BOUNDARY_SWAP_LAMBDA_T4
    unset SDAR_LAMBDA_COMMIT_EXACT SDAR_LAMBDA_COMMIT_WEIGHT SDAR_LAYER_LAMBDA_SCALE SDAR_DLLM_THRESHOLD
    rm -rf "$out/$name"
    before=$(cached_kb)
    echo "$(date -Is) START $name model=ar pure_g3=1 local=$SDAR_MOE_LOCAL hf=$SDAR_HIT_FIRST_MODE cg=$SDAR_DECODE_CUDA_GRAPH cached_kb=$before"
    "$base/runtime/bin/python" "$g3/entry/run_fixed.py" ar "$out/manifest_256.json"  "$out/reference_256.json" "$out/$name" "$out/ids.txt" 4 > "$out/$name.log" 2>&1 || code=$?
    after=$(cached_kb)
    printf '%s\n' "$code" > "$out/$name.exit"
    echo "$(date -Is) FINISH $name exit=$code cached_kb=$after delta_kb=$((after-before))"
    test "$code" -eq 0
}

# SDAR first, then AR
run_sdar_arm s2 0.007 0.018 1.0 ""
run_ar_arm ar
"$base/runtime/bin/python" "$out/report_g3_80.py" | tee "$out/REPORT_80.txt"
echo "$(date -Is) ALL_COMPLETE"

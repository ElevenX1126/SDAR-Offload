#!/usr/bin/env bash
set -euo pipefail

RUN="${SDAR_ROOT:-/path/to/sdar-workspace}/runs/bf16-allin-20261230"
BASE="${SDAR_ROOT:-/path/to/sdar-workspace}"
CODEX_DIR="$BASE/runs/bf16-moe-graph-20261230"
STAGE1_DIR="$BASE/runs/bf16-stage1-20261229"
KBENCH_DIR="$BASE/runs/bf16-kernels-bench-20261230"
PY="$BASE/runtime/bin/python"

mkdir -p "$RUN"
cd "$RUN"

echo "=== [SETUP] Preparing isolated All-In overlay in $RUN ==="
if [ ! -f "$RUN/.allin_patched" ]; then
    rm -rf "$RUN/overlay"
    cp -a "$CODEX_DIR/overlay" "$RUN/overlay"
fi
if [ ! -d "$RUN/entry" ]; then
    cp -a "$CODEX_DIR/entry" "$RUN/entry"
fi
rm -rf "$RUN/packs"
mkdir -p "$RUN/packs"
for m in "$STAGE1_DIR/packs"/*; do
    ln -sfn "$m" "$RUN/packs/$(basename "$m")"
done
for f in id1.txt ids_8cat.txt manifest_64.json reference_64.json manifest_128.json reference_128.json; do
    ln -sfn "$CODEX_DIR/$f" "$RUN/$f"
done

# Copy compiled GB10 BF16 libraries from microbenchmark run
cp -f "$KBENCH_DIR/results/build_p0/libgemv_bf16_gb10.so" "$RUN/libgemv_bf16_gb10.so"
cp -f "$KBENCH_DIR/results/build_p1/libmoe_bf16_gb10.so" "$RUN/libmoe_bf16_gb10.so"

# Apply All-In patch cleanly once
if [ ! -f "$RUN/.allin_patched" ]; then
    "$PY" "$RUN/patch_allin.py" \
        --overlay "$RUN/overlay" \
        --kernels-dir "$RUN" \
        --triton-json "$KBENCH_DIR/results/E=32,N=768,device_name=NVIDIA_GB10.json"
    touch "$RUN/.allin_patched"
fi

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
export SDAR_TL=0 SDAR_TRACE_ROUTES=0
unset SDAR_PAIR_MODES SDAR_BOUNDARY_SWAP_ALPHA SDAR_BOUNDARY_SWAP_CAP SDAR_SWAP_DRYRUN SDAR_SWAP_LOG SDAR_OPT5A_DEBUG

run_one() {
    local arm="$1"      # ar | s2
    local limit="$2"    # 64 | 128
    local ids="$3"      # id1.txt | ids_8cat.txt
    local local_m="$4"  # 0 | 3
    local gemv="$5"     # 0 | 1
    local moe="$6"      # 0 | 1
    local name="$7"

    local out="$RUN/$name"
    rm -rf "$out" "$out.log" "$out.exit"

    local model="ar"
    if [[ "$arm" == "s2" ]]; then
        model="b4"
        export SDAR_BOUNDARY_SWAP=lam SDAR_BOUNDARY_SWAP_IMPL=greedy SDAR_BOUNDARY_SWAP_DENOISE=1
        export SDAR_LAMBDA_COMMIT_EXACT=0 SDAR_DLLM_THRESHOLD=0.85
        export SDAR_BOUNDARY_SWAP_LAMBDA=0.007 SDAR_BOUNDARY_SWAP_LAMBDA_T4=0.018
        export SDAR_LAMBDA_COMMIT_WEIGHT=1.0 SDAR_LAYER_LAMBDA_SCALE=""
    else
        unset SDAR_BOUNDARY_SWAP SDAR_BOUNDARY_SWAP_IMPL SDAR_BOUNDARY_SWAP_DENOISE
        unset SDAR_BOUNDARY_SWAP_LAMBDA SDAR_BOUNDARY_SWAP_LAMBDA_T4 SDAR_LAMBDA_COMMIT_EXACT
        unset SDAR_LAMBDA_COMMIT_WEIGHT SDAR_LAYER_LAMBDA_SCALE SDAR_DLLM_THRESHOLD
    fi

    export SDAR_MOE_LOCAL="$local_m"
    export SDAR_GB10_GEMV="$gemv"
    export SDAR_GB10_MOE="$moe"

    echo "$(date -Is) START $name (arm=$arm limit=$limit local=$local_m gemv=$gemv moe=$moe)"
    "$PY" "$RUN/entry/run_fixed.py" "$model" "$RUN/manifest_${limit}.json" "$RUN/reference_${limit}.json" "$out" "$RUN/$ids" 4 > "$out.log" 2>&1
    rc=$?
    echo "$rc" > "$out.exit"
    echo "$(date -Is) DONE  $name (rc=$rc)"
    return $rc
}

echo "=== [STEP 1] 64-Token All-In Correctness & Activation Verification ==="
[ -f "$RUN/v64_ar_base.exit" ] && [ "$(cat "$RUN/v64_ar_base.exit")" = "0" ] || run_one ar 64 id1.txt 0 0 0 v64_ar_base
[ -f "$RUN/v64_ar_allin.exit" ] && [ "$(cat "$RUN/v64_ar_allin.exit")" = "0" ] || run_one ar 64 id1.txt 3 1 1 v64_ar_allin
[ -f "$RUN/v64_s2_base.exit" ] && [ "$(cat "$RUN/v64_s2_base.exit")" = "0" ] || run_one s2 64 id1.txt 0 0 0 v64_s2_base
[ -f "$RUN/v64_s2_allin.exit" ] && [ "$(cat "$RUN/v64_s2_allin.exit")" = "0" ] || run_one s2 64 id1.txt 3 1 1 v64_s2_allin

"$PY" "$RUN/report_allin.py" --run-root "$RUN" --mode verify64 | tee "$RUN/VERIFY64.txt"

echo ""
echo "=== [STEP 2] 8-Item x 128-Tok 4-Arm Paired Ablation ==="
# S2 first (faster ~4 min for 4 arms), then AR (~8 min for 4 arms)
run_one s2 128 ids_8cat.txt 0 0 0 b8_s2_A_base
run_one s2 128 ids_8cat.txt 3 0 0 b8_s2_B_local
run_one s2 128 ids_8cat.txt 3 1 0 b8_s2_C_local_p0
run_one s2 128 ids_8cat.txt 3 1 1 b8_s2_D_allin

run_one ar 128 ids_8cat.txt 0 0 0 b8_ar_A_base
run_one ar 128 ids_8cat.txt 3 0 0 b8_ar_B_local
run_one ar 128 ids_8cat.txt 3 1 0 b8_ar_C_local_p0
run_one ar 128 ids_8cat.txt 3 1 1 b8_ar_D_allin

"$PY" "$RUN/report_allin.py" --run-root "$RUN" --mode bench8 | tee "$RUN/REPORT_ALLIN.txt"
echo "=== ALL-IN VALIDATION AND 4-ARM ABLATION COMPLETE ==="

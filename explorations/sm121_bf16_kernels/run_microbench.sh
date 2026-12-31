#!/usr/bin/env bash
set -euo pipefail

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="${CUDA_HOME}/bin:${PATH}"
export MAX_JOBS="${MAX_JOBS:-8}"
export PYTHONUNBUFFERED=1
PY="${PY:-${SDAR_ROOT:-/path/to/sdar-workspace}/runtime/bin/python}"
OVERLAY="${OVERLAY:-${SDAR_ROOT:-/path/to/sdar-workspace}/runs/bf16-stage1-20261229/overlay}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/results}"
mkdir -p "${OUT_DIR}"

echo "=== [1/3] P0: GB10 BF16 Dense GEMV / Small-M Microbenchmark ==="
"${PY}" "${SCRIPT_DIR}/bench_p0_gemv.py" \
    --build-dir "${OUT_DIR}/build_p0" \
    --out-json "${OUT_DIR}/p0_gemv_report.json" \
    | tee "${OUT_DIR}/p0_gemv.log"

echo ""
echo "=== [2/3] P1-A: GB10 BF16 Triton fused_moe Autotuner (E=32, N=768) ==="
"${PY}" "${SCRIPT_DIR}/tune_p1_triton_moe.py" \
    --sglang-overlay "${OVERLAY}" \
    --out-config "${OUT_DIR}/E=32,N=768,device_name=NVIDIA_GB10.json" \
    --out-report "${OUT_DIR}/p1a_triton_tune.json" \
    | tee "${OUT_DIR}/p1a_triton_tune.log"

echo ""
echo "=== [3/3] P1-B: 32-Slot Fused BF16 MoE CUDA vs Triton Head-to-Head ==="
"${PY}" "${SCRIPT_DIR}/bench_p1_moe.py" \
    --sglang-overlay "${OVERLAY}" \
    --tuned-json "${OUT_DIR}/E=32,N=768,device_name=NVIDIA_GB10.json" \
    --build-dir "${OUT_DIR}/build_p1" \
    --out-json "${OUT_DIR}/p1b_moe_report.json" \
    | tee "${OUT_DIR}/p1b_moe.log"

echo ""
echo "=== ALL MICROBENCHMARKS COMPLETE: ${OUT_DIR} ==="

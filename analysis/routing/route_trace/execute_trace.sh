#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=$PWD
project=$HOME/sdar
runs=$project/runs
smoke=$runs/sglang-smoke-20261120-JCtBe3
runtime=$runs/sglang-redhat-eagle3-20261122-LBZ3X1
pilot=$runs/qwen-eagle3-pilot-20261124
python=$smoke/.venv/bin/python
integration=$runtime/integrations/sglang_ssd
manifest=$pilot/manifest.json
reference=$pilot/reference.json
trace_overlay=$out/overlay

export CUDA_HOME=/usr/local/cuda
export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
export PATH=$smoke/.venv/bin:$CUDA_HOME/bin:$PATH
export TRITON_CACHE_DIR=$smoke/triton-cache
export FLASHINFER_WORKSPACE_BASE=$smoke/flashinfer
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export EXPERT_BENCH_DEVICE_STAT=/sys/class/block/nvme0n1/stat
export PYTHONPATH=$trace_overlay:$integration:$integration/benchmark

trap 'printf "%s\n" "$?" > "$out/run.exit"' EXIT
test "$(hostname)" = spark-gb10-b

for variant in fused unfused; do
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    if [[ -n ${pids// /} ]]; then
        printf '%s GPU occupied before %s. PID(s) %s\n' "$(date -Is)" "$variant" "$pids" >&2
        exit 1
    fi
    echo "$(date -Is) Starting b4 0.80 $variant detailed route trace"
    code=0
    "$python" benchmark_trace.py "$variant" "$manifest" "$reference" "$out/$variant" > "$variant.log" 2>&1 || code=$?
    echo "$code" > "$variant.exit"
    echo "$(date -Is) Completed $variant route trace, exit $code"
    test "$code" -eq 0
done

echo "$(date -Is) Completed both detailed route traces"

#!/bin/bash
# Use the project's local overlays. No SSH or real checkpoints are required.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=${1:-$(cd "$here/../.." && pwd)}
src="$repo/sdar_offload/sglang-0.5.23/files"
experiment="$repo/artifacts/execution/20261222/spark12-hit-first"
test -e "$experiment/overrides/ssd_benchmark.py"
run=$(mktemp -d)
export PYTHONDONTWRITEBYTECODE=1
for arm in experiment legacy; do
  if [[ "$arm" == experiment ]]; then helpers="$experiment"; else helpers="$repo/sdar_offload/bench/speed"; fi
  python3 "$here/install.py" "$src" "$helpers" "$run/$arm"
  if [[ "$arm" == experiment ]]; then
    cp "$experiment/overrides/ssd_benchmark.py" "$run/$arm/sglang/srt/layers/moe/paged_experts/"
  fi
  PYTHONPATH="$run/$arm" python3 "$here/test_store.py"
done
echo "Local test overlays in $run"

#!/usr/bin/env bash
# Build the zero-dependency C extensions required by pure G3 on Linux (aarch64/x86_64).
# Usage: bash build_csrc.sh <target_overlay_dir>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OVERLAY_DIR="${1:-}"
if [[ -z "$OVERLAY_DIR" || ! -d "$OVERLAY_DIR/sglang/srt/layers/moe/paged_experts" ]]; then
    echo "Usage: bash $0 <target_overlay_dir>" >&2
    exit 2
fi

gcc -O3 -shared -fPIC \
    -o "$OVERLAY_DIR/_uring_reader_v3.so" \
    "$SCRIPT_DIR/_uring_reader_v3.c"

gcc -O3 -fno-fast-math -ffp-contract=off -shared -fPIC \
    -o "$OVERLAY_DIR/sglang/srt/layers/moe/paged_experts/_opt5a_route.so" \
    "$SCRIPT_DIR/_opt5a_route.c"

echo "[OK] Built _uring_reader_v3.so and _opt5a_route.so into $OVERLAY_DIR"

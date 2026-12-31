#!/usr/bin/env bash
# Rebuild a clean pure-G3 SGLang 0.5.23 overlay from an official sglang==0.5.23 installation.
# Usage: bash engine/apply_overlay.sh <official_site_packages_sglang_dir> <target_overlay_dir>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OFFICIAL_SGLANG="${1:-}"
TARGET_OVERLAY="${2:-}"

if [[ -z "$OFFICIAL_SGLANG" || -z "$TARGET_OVERLAY" || ! -d "$OFFICIAL_SGLANG/srt" ]]; then
    echo "Usage: bash $0 <official_site_packages_sglang_dir> <target_overlay_dir>" >&2
    exit 2
fi

if command -v sha256sum >/dev/null 2>&1; then
    SHA_CMD=(sha256sum -c)
elif command -v shasum >/dev/null 2>&1; then
    SHA_CMD=(shasum -a 256 -c)
else
    echo "Error: neither sha256sum nor shasum found in PATH" >&2
    exit 1
fi

mkdir -p "$TARGET_OVERLAY"
rsync -a --delete --exclude='__pycache__' --exclude='*.pyc' \
    "$OFFICIAL_SGLANG/" "$TARGET_OVERLAY/sglang/"

echo "[1/4] Verifying official SGLang 0.5.23 baseline SHA256..."
(cd "$TARGET_OVERLAY" && "${SHA_CMD[@]}" "$SCRIPT_DIR/patches/SHA256SUMS.official-0.5.23")

echo "[2/4] Applying patches/sglang-0.5.23-to-g3.patch..."
(cd "$TARGET_OVERLAY" && patch -p1 < "$SCRIPT_DIR/patches/sglang-0.5.23-to-g3.patch")

echo "[3/4] Installing runtime modules and compiling zero-dependency C extensions..."
cp -f "$SCRIPT_DIR/runtime_modules/bf16_uring_store.py" "$TARGET_OVERLAY/"
cp -f "$SCRIPT_DIR/runtime_modules/pager_timing.py" "$TARGET_OVERLAY/"
bash "$SCRIPT_DIR/csrc/build_csrc.sh" "$TARGET_OVERLAY"

echo "[4/4] Verifying resulting Pure G3 overlay SHA256 (23 files)..."
(cd "$TARGET_OVERLAY" && "${SHA_CMD[@]}" "$SCRIPT_DIR/patches/SHA256SUMS.g3")

echo "[DONE] Clean Pure G3 overlay ready at: $TARGET_OVERLAY"

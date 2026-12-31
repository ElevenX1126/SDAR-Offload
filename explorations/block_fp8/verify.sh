#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
test "$(cat pack.exit)" = 0
test ! -e verify.exit
trap 'printf "%s\n" "$?" > verify.exit' EXIT
date -Is
sha256sum -c pack.sha256
sha256sum verify.py verify.sh > verify.sha256
for mode in forward slots; do
  for name in Qwen3-30B-A3B-Instruct-2507 SDAR-30B-A3B-Chat; do
    python -u verify.py "$name" "$mode"
  done
done
date -Is
echo ALL_VERIFIED

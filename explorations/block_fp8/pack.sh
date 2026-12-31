#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
test ! -e pack.exit
trap 'printf "%s\n" "$?" > pack.exit' EXIT
date -Is
sha256sum pack.py install.py fp8_layout.py test_store.py env.sh pack.sh > pack.sha256
python install.py "$REF/overlay" "$BASE/experiment" "$RUN/overlay"
python -u pack.py
date -Is

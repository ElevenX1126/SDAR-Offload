#!/bin/bash
R=${SDAR_ROOT:-/path/to/sdar-workspace}/runs/mtbench80-bf16-g3-20261230
echo "=== TIME: $(date -Is) ==="
echo "=== PROCESS ==="
ps -eo pid,etimes,pcpu,pmem,args | grep -E "mtbench80-bf16-g3-20261230|sglang::scheduler" | grep -v grep || true
echo "=== LAUNCH LOG ==="
cat "$R/launch.log" 2>/dev/null || true
echo "=== EXIT FILES ==="
for f in s2.exit ar.exit run.exit; do
    [ -f "$R/$f" ] && echo "$f=$(cat "$R/$f")"
done
echo "=== BCG CAPTURE ==="
grep -E "\[OPT5B-BCG\]|\[GB10-OPS\]" "$R/s2.log" "$R/ar.log" 2>/dev/null | head -n 30 || true
echo "=== S2 PROGRESS ==="
s2c=$(grep -c "ITEM_COMPLETE" "$R/s2.log" 2>/dev/null || true)
echo "s2_items_done=${s2c:-0}/80"
grep "ITEM_COMPLETE" "$R/s2.log" 2>/dev/null | tail -n 5 || true
echo "=== AR PROGRESS ==="
arc=$(grep -c "ITEM_COMPLETE" "$R/ar.log" 2>/dev/null || true)
echo "ar_items_done=${arc:-0}/80"
grep "ITEM_COMPLETE" "$R/ar.log" 2>/dev/null | tail -n 5 || true
if [ -f "$R/REPORT_80.txt" ]; then
    echo "=== REPORT_80_READY ==="
    cat "$R/REPORT_80.txt"
fi

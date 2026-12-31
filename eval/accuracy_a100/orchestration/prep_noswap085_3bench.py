"""Prepare 4-GPU noswap th=0.85 3-bench (gsm8k + math500 + ifeval, 2360 items) run dir."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path("/path/to/sdar-a100/runs")
T = ROOT / "sdar-b4-noswap-th085-32-pinned-code2-dsw-2gpu-20261221-115201"
FULL = ROOT / "sdar-b4-lam010-th08-32-pinned-6bench-4gpu-cpu32-20261209-091320"
ts = sys.argv[1]
N = ROOT / f"sdar-b4-noswap-th085-32-pinned-3bench-dsw-4gpu-{ts}"
N.mkdir()

for f in ("assets-ready", "b4-upstream.json", "backing_store.py", "pilot_evaluator.py",
          "scorer-preflight.json", "run_sdar.py", "sdar-dllm.yaml", "frozen.json",
          "score_sdar.py", "launch.sh", "stage_hot.py"):
    shutil.copy2(T / f, N / f)
shutil.copytree(T / "overlay", N / "overlay", symlinks=True)

full_m = json.loads((FULL / "manifest.json").read_text())
wanted = {"gsm8k", "math500", "ifeval"}
sub_items = [x for x in full_m["items"] if x["benchmark"] in wanted]
by_b = {}
for x in sub_items:
    by_b[x["benchmark"]] = by_b.get(x["benchmark"], 0) + 1
assert by_b == {"gsm8k": 1319, "math500": 500, "ifeval": 541}, by_b
assert len({x["dataset_abbr"] for x in sub_items}) == 3

sub_m = {
    "counts": full_m["counts"],
    "sampling": full_m["sampling"],
    "items": sub_items,
    "pilot": [],
    "data_sha256": full_m["data_sha256"],
}
m_bytes = (json.dumps(sub_m, ensure_ascii=False) + "\n").encode("utf-8")
(N / "manifest.json").write_bytes(m_bytes)
m_sha = hashlib.sha256(m_bytes).hexdigest()

(N / "manifest-summary.json").write_text(json.dumps({
    "counts": by_b,
    "total": len(sub_items),
    "longest_input_tokens": {
        b: max(len(x["input_ids"]) for x in sub_items if x["benchmark"] == b) for b in by_b
    },
    "manifest_sha256": m_sha,
    "workers": 4,
}, indent=2) + "\n")

fr = json.loads((N / "frozen.json").read_text())
assert fr["threshold"] == 0.85 and fr["routing"]["fused"] == "off"
fr["workers"] = 4
fr["manifest_sha256"] = m_sha
(N / "frozen.json").write_text(json.dumps(fr, indent=2) + "\n")


def sub(p, old, new):
    s = p.read_text()
    assert s.count(old) == 1, (str(p), old, s.count(old))
    p.write_text(s.replace(old, new, 1))


sub(N / "score_sdar.py", "assert len(datasets) == 2", "assert len(datasets) == 3")
sub(N / "score_sdar.py",
    'abbr = "sdar-b4-noswap-th085-dsw-pinned-32"',
    'abbr = "sdar-b4-noswap-th085-3bench-dsw-pinned-32"')
sub(N / "launch.sh",
    "mapfile -t gpus < <(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n '1,2p')\n",
    "mapfile -t gpus < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)\n")
sub(N / "launch.sh",
    """test "$(grep -c 'A100-SXM4-80GB' "$run/gpus.csv")" -ge "$expected_gpus\"""",
    """test "$(grep -c 'A100-SXM4-80GB' "$run/gpus.csv")" -eq "$expected_gpus\"""")
sub(N / "launch.sh",
    "sdar-b4-noswap-th085-code2-XXXXXX",
    "sdar-b4-noswap-th085-3bench-XXXXXX")
sub(N / "launch.sh",
    'echo "$(date -Is) Both code benchmarks scored"',
    'echo "$(date -Is) All three benchmarks scored"')

print("PREPARED", N.name, "counts=", by_b, "total=", len(sub_items), "manifest_sha=", m_sha[:12])

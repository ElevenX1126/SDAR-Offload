"""Prepare 4-GPU IFEval (541 items) run dir for commit_w2 + lam=0.010 (th=0.85)."""
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path("/path/to/sdar-a100/runs")
T = ROOT / "sdar-b4-cw2-lam010-th085-32-pinned-code2-dsw-4gpu-20261221-160056"
FULL = ROOT / "sdar-b4-lam010-th08-32-pinned-6bench-4gpu-cpu32-20261209-091320"
ts = sys.argv[1]
N = ROOT / f"sdar-b4-cw2-lam010-th085-32-pinned-ifeval-dsw-4gpu-{ts}"
if not N.exists():
    N.mkdir()
    for f in ("assets-ready", "b4-upstream.json", "backing_store.py", "pilot_evaluator.py",
              "scorer-preflight.json", "run_sdar.py", "sdar-dllm.yaml", "frozen.json",
              "score_sdar.py", "launch.sh", "stage_hot.py"):
        shutil.copy2(T / f, N / f)
    shutil.copytree(T / "overlay", N / "overlay", symlinks=True)

full_m = json.loads((FULL / "manifest.json").read_text())
ife_items = [x for x in full_m["items"] if x["dataset_abbr"] == "IFEval"]
assert len(ife_items) == 541, len(ife_items)
sub_m = {
    "counts": full_m["counts"],
    "sampling": full_m["sampling"],
    "items": ife_items,
    "pilot": [],
    "data_sha256": full_m["data_sha256"],
}
m_bytes = (json.dumps(sub_m, ensure_ascii=False) + "\n").encode("utf-8")
(N / "manifest.json").write_bytes(m_bytes)
m_sha = hashlib.sha256(m_bytes).hexdigest()

(N / "manifest-summary.json").write_text(json.dumps({
    "counts": {"ifeval": len(ife_items)},
    "total": len(ife_items),
    "longest_input_tokens": {"ifeval": max(len(x["input_ids"]) for x in ife_items)},
    "manifest_sha256": m_sha,
    "workers": 4,
}, indent=2) + "\n")

fr = json.loads((N / "frozen.json").read_text())
assert fr["threshold"] == 0.85 and fr["workers"] == 4
assert fr["routing"] == {
    "mode": "lam", "fused": True, "ordinary_denoise": True, "implementation": "greedy",
    "price": 0.01, "price_t4": 0.01, "commit_exact": False, "commit_weight": 2.0,
}
fr["manifest_sha256"] = m_sha
(N / "frozen.json").write_text(json.dumps(fr, indent=2) + "\n")


def sub(p, old, new):
    s = p.read_text()
    assert s.count(old) == 1, (str(p), old, s.count(old))
    p.write_text(s.replace(old, new, 1))


sub(N / "score_sdar.py", "assert len(datasets) == 2", "assert len(datasets) == 1")
sub(N / "score_sdar.py",
    'abbr = "sdar-b4-cw2-lam010-th085-dsw-pinned-32"',
    'abbr = "sdar-b4-cw2-lam010-th085-ifeval-dsw-pinned-32"')
sub(N / "launch.sh",
    "sdar-b4-cw2-lam010-th085-code2-XXXXXX",
    "sdar-b4-cw2-lam010-th085-ifeval-XXXXXX")
sub(N / "launch.sh",
    'echo "$(date -Is) Both code benchmarks scored"',
    'echo "$(date -Is) IFEval benchmark scored"')

print("PREPARED", N.name, "items=", len(ife_items), "manifest_sha=", m_sha[:12])

"""Prepare cw2+lam0.012 and T8(w2,0.018)+T4(0.012) code2 run dirs (th=0.85, 2 GPUs each)."""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path("/path/to/sdar-a100/runs")
T = ROOT / "sdar-b4-cw2-lam010-th085-32-pinned-code2-dsw-4gpu-20261221-160056"
ts = sys.argv[1]

jobs = [
    (f"sdar-b4-cw2-lam012-th085-32-pinned-code2-dsw-2gpu-{ts}", "0.012", "0.012", "1,2p", "cw2-lam012"),
    (f"sdar-b4-t8w2lam018-t4lam012-th085-32-pinned-code2-dsw-2gpu-{ts}", "0.018", "0.012", "3,4p", "t8w2lam018-t4lam012"),
]


def sub(p, old, new):
    s = p.read_text()
    assert s.count(old) == 1, (str(p), old, s.count(old))
    p.write_text(s.replace(old, new, 1))


for name, l8, l4, gl, tag in jobs:
    N = ROOT / name
    N.mkdir()
    for f in ("assets-ready", "b4-upstream.json", "backing_store.py", "pilot_evaluator.py",
              "scorer-preflight.json", "run_sdar.py", "sdar-dllm.yaml", "frozen.json",
              "score_sdar.py", "manifest.json", "manifest-summary.json", "launch.sh", "stage_hot.py"):
        shutil.copy2(T / f, N / f)
    shutil.copytree(T / "overlay", N / "overlay", symlinks=True)

    fr = json.loads((N / "frozen.json").read_text())
    assert fr["threshold"] == 0.85 and fr["workers"] == 4
    fr["workers"] = 2
    fr["routing"]["price"] = float(l8)
    fr["routing"]["price_t4"] = float(l4)
    (N / "frozen.json").write_text(json.dumps(fr, indent=2) + "\n")

    sub(N / "score_sdar.py",
        "sdar-b4-cw2-lam010-th085-dsw-pinned-32",
        f"sdar-b4-{tag}-th085-dsw-pinned-32")
    sub(N / "launch.sh",
        "export SDAR_BOUNDARY_SWAP_LAMBDA=0.010 SDAR_BOUNDARY_SWAP_LAMBDA_T4=0.010 SDAR_TRACE_ROUTES=0\n",
        f"export SDAR_BOUNDARY_SWAP_LAMBDA={l8} SDAR_BOUNDARY_SWAP_LAMBDA_T4={l4} SDAR_TRACE_ROUTES=0\n")
    sub(N / "launch.sh",
        "mapfile -t gpus < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)\n",
        f"mapfile -t gpus < <(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n '{gl}')\n")
    sub(N / "launch.sh",
        """test "$(grep -c 'A100-SXM4-80GB' "$run/gpus.csv")" -eq "$expected_gpus\"""",
        """test "$(grep -c 'A100-SXM4-80GB' "$run/gpus.csv")" -ge "$expected_gpus\"""")
    sub(N / "launch.sh",
        "sdar-b4-cw2-lam010-th085-code2-XXXXXX",
        f"sdar-b4-{tag}-th085-code2-XXXXXX")
    print("PREPARED", name, flush=True)

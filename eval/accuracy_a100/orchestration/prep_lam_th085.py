"""Prepare lambda/th0.85 code2 run dir from the lam010 th0.85 template (run in /path/to/sdar-a100/runs)."""
import json
import shutil
import sys
from pathlib import Path

lam, gpu_lines, name = sys.argv[1], sys.argv[2], sys.argv[3]   # e.g. 0.006 "1,2p" <dir>
T = Path("sdar-b4-lam010-th085-32-pinned-code2-dsw-4gpu-20261221-111218")
N = Path(name)
N.mkdir()
for f in ("assets-ready", "b4-upstream.json", "backing_store.py", "pilot_evaluator.py", "scorer-preflight.json",
          "run_sdar.py", "sdar-dllm.yaml", "frozen.json", "score_sdar.py", "manifest.json",
          "manifest-summary.json", "launch.sh", "stage_hot.py"):
    shutil.copy2(T / f, N / f)
shutil.copytree(T / "overlay", N / "overlay", symlinks=True)


def sub(f, old, new):
    p = N / f
    s = p.read_text()
    assert s.count(old) == 1, (f, old, s.count(old))
    p.write_text(s.replace(old, new))


tag = "lam" + lam.replace("0.", "")          # lam006 / lam008
fr = json.loads((N / "frozen.json").read_text())
assert fr["routing"]["price"] == 0.01 and fr["threshold"] == 0.85 and fr["workers"] == 4
fr["routing"]["price"] = float(lam)
fr["workers"] = 2
(N / "frozen.json").write_text(json.dumps(fr, indent=2) + "\n")
sub("launch.sh", "export SDAR_BOUNDARY_SWAP_LAMBDA=0.010 ", f"export SDAR_BOUNDARY_SWAP_LAMBDA={lam} ")
sub("launch.sh", "mapfile -t gpus < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)\n",
    f"mapfile -t gpus < <(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n '{gpu_lines}')\n")
sub("launch.sh", """test "$(grep -c 'A100-SXM4-80GB' "$run/gpus.csv")" -eq "$expected_gpus\"""",
    """test "$(grep -c 'A100-SXM4-80GB' "$run/gpus.csv")" -ge "$expected_gpus\"""")
sub("launch.sh", "sdar-b4-lam010-th085-code2-XXXXXX", f"sdar-b4-{tag}-th085-code2-XXXXXX")
sub("score_sdar.py", 'abbr = "sdar-b4-lam010-th085-dsw-pinned-32"', f'abbr = "sdar-b4-{tag}-th085-dsw-pinned-32"')
print("prepared", N)

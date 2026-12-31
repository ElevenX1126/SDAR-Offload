"""Prepare commit_exact+lam0.010 and commit_w4+lam0.020 code2 run dirs (th=0.85, 2 GPUs each)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path("/path/to/sdar-a100/runs")
T = ROOT / "sdar-b4-lam010-th085-32-pinned-code2-dsw-4gpu-20261221-111218"
PATCH = Path("/path/to/sdar-a100/analysis/patch_commit_protect.py")

ts = sys.argv[1]
jobs = [
    (f"sdar-b4-lam010-cexact-th085-32-pinned-code2-dsw-2gpu-{ts}", "0.010", True, 1.0, "1,2p", "lam010-cexact"),
    (f"sdar-b4-lam020-cw4-th085-32-pinned-code2-dsw-2gpu-{ts}", "0.020", False, 4.0, "3,4p", "lam020-cw4"),
]


def sub(p, old, new):
    s = p.read_text()
    assert s.count(old) == 1, (str(p), old[:80], s.count(old))
    p.write_text(s.replace(old, new, 1))


for name, lam, cexact, cw, gpu_lines, tag in jobs:
    N = ROOT / name
    N.mkdir()
    for f in ("assets-ready", "b4-upstream.json", "backing_store.py", "pilot_evaluator.py",
              "scorer-preflight.json", "run_sdar.py", "sdar-dllm.yaml", "frozen.json",
              "score_sdar.py", "manifest.json", "manifest-summary.json", "launch.sh", "stage_hot.py"):
        shutil.copy2(T / f, N / f)
    shutil.copytree(T / "overlay", N / "overlay", symlinks=True)
    shutil.copy2(PATCH, N / "patch_commit_protect.py")

    subprocess.run(
        [sys.executable, str(PATCH),
         str(N / "overlay/sglang/srt/layers/moe/paged_experts/executor.py"),
         str(N / "run_sdar.py")],
        check=True,
    )

    fr = json.loads((N / "frozen.json").read_text())
    assert fr["threshold"] == 0.85 and fr["workers"] == 4
    fr["workers"] = 2
    fr["routing"]["price"] = float(lam)
    fr["routing"]["commit_exact"] = cexact
    fr["routing"]["commit_weight"] = float(cw)
    (N / "frozen.json").write_text(json.dumps(fr, indent=2) + "\n")

    sub(N / "score_sdar.py",
        'abbr = "sdar-b4-lam010-th085-dsw-pinned-32"',
        f'abbr = "sdar-b4-{tag}-th085-dsw-pinned-32"')

    extra_env = (
        f"export SDAR_LAMBDA_COMMIT_EXACT={'1' if cexact else '0'} "
        f"SDAR_LAMBDA_COMMIT_WEIGHT={cw}\n"
    )
    sub(N / "launch.sh",
        "export SDAR_BOUNDARY_SWAP_LAMBDA=0.010 SDAR_TRACE_ROUTES=0\n",
        f"export SDAR_BOUNDARY_SWAP_LAMBDA={lam} SDAR_TRACE_ROUTES=0\n{extra_env}")
    sub(N / "launch.sh",
        "mapfile -t gpus < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)\n",
        f"mapfile -t gpus < <(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n '{gpu_lines}')\n")
    sub(N / "launch.sh",
        """test "$(grep -c 'A100-SXM4-80GB' "$run/gpus.csv")" -eq "$expected_gpus\"""",
        """test "$(grep -c 'A100-SXM4-80GB' "$run/gpus.csv")" -ge "$expected_gpus\"""")
    sub(N / "launch.sh",
        "sdar-b4-lam010-th085-code2-XXXXXX",
        f"sdar-b4-{tag}-th085-code2-XXXXXX")
    print("PREPARED", name, flush=True)

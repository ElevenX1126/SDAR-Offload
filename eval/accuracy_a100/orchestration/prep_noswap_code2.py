"""Prepare no-swap code2 run dir with a given threshold and GPU slice (run in /path/to/sdar-a100/runs)."""
import json
import shutil
import sys
from pathlib import Path

thr, gpu_lines, name = sys.argv[1], sys.argv[2], sys.argv[3]   # e.g. 0.85 "1,2p" <dir>
T = Path("sdar-b4-noswap-th07-32-pinned-6bench-3gpu-cpu12-20261208-094220")
C = Path("sdar-b4-alpha048-th08-32-pinned-code2-dsw-3gpu-20261210-175927")
N = Path(name)
N.mkdir()
for f in ("assets-ready", "b4-upstream.json", "backing_store.py", "pilot_evaluator.py", "scorer-preflight.json",
          "run_sdar.py", "sdar-dllm.yaml", "frozen.json", "score_sdar.py"):
    shutil.copy2(T / f, N / f)
for f in ("manifest.json", "manifest-summary.json", "launch.sh", "stage_hot.py"):
    shutil.copy2(C / f, N / f)
shutil.copytree(T / "overlay", N / "overlay", symlinks=True)


def sub(f, old, new):
    p = N / f
    s = p.read_text()
    assert s.count(old) == 1, (f, old, s.count(old))
    p.write_text(s.replace(old, new))


tag = "th" + thr.replace("0.", "0")  # th085 / th09
sub("sdar-dllm.yaml", "threshold: 0.7\n", f"threshold: {thr}\n")
fr = json.loads((N / "frozen.json").read_text())
assert fr["threshold"] == 0.7 and fr["routing"]["fused"] == "off"
fr["threshold"] = float(thr)
fr["workers"] = 2
fr["manifest_sha256"] = json.loads((C / "frozen.json").read_text())["manifest_sha256"]
(N / "frozen.json").write_text(json.dumps(fr, indent=2) + "\n")
sub("run_sdar.py", 'assert dllm.algorithm_config["threshold"] == 0.7\n', f'assert dllm.algorithm_config["threshold"] == {thr}\n')
sub("score_sdar.py", 'evidence["threshold"] == 0.7\n', f'evidence["threshold"] == {thr}\n')
sub("score_sdar.py", 'abbr = "sdar-b4-noswap-th07-a100-pinned-32"', f'abbr = "sdar-b4-noswap-{tag}-dsw-pinned-32"')
sub("score_sdar.py", "assert len(datasets) == 62", "assert len(datasets) == 2")
sub("launch.sh",
    "unset SDAR_BOUNDARY_SWAP_UNDO\nexport SDAR_BOUNDARY_SWAP=all SDAR_BOUNDARY_SWAP_DENOISE=1\n"
    "export SDAR_BOUNDARY_SWAP_IMPL=vec SDAR_BOUNDARY_SWAP_ALPHA=0.48 SDAR_TRACE_ROUTES=0\n",
    "unset SDAR_BOUNDARY_SWAP SDAR_BOUNDARY_SWAP_DENOISE SDAR_BOUNDARY_SWAP_IMPL SDAR_BOUNDARY_SWAP_ALPHA\n"
    "unset SDAR_BOUNDARY_SWAP_LAMBDA SDAR_BOUNDARY_SWAP_CAP SDAR_BOUNDARY_SWAP_UNDO SDAR_SWAP_DRYRUN SDAR_SWAP_LOG SDAR_SWAP_TIMING\n"
    "export SDAR_TRACE_ROUTES=0\n")
sub("launch.sh", "mapfile -t gpus < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)\n",
    f"mapfile -t gpus < <(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n '{gpu_lines}')\n")
sub("launch.sh", """test "$(grep -c 'A100-SXM4-80GB' "$run/gpus.csv")" -eq "$expected_gpus\"""",
    """test "$(grep -c 'A100-SXM4-80GB' "$run/gpus.csv")" -ge "$expected_gpus\"""")
sub("launch.sh", "sdar-b4-alpha048-code2-XXXXXX", f"sdar-b4-noswap-{tag}-code2-XXXXXX")
print("prepared", N)

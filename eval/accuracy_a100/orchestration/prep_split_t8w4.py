"""Prepare T8(w4, lam=0.018) + T4(lam=0.010) 4-GPU code2 run dir on A100."""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path("/path/to/sdar-a100/runs")
T = ROOT / "sdar-b4-lam020-cw4-th085-32-pinned-code2-dsw-2gpu-20261221-142218"
ts = sys.argv[1]
N = ROOT / f"sdar-b4-t8w4lam018-t4lam010-th085-32-pinned-code2-dsw-4gpu-{ts}"
N.mkdir()

for f in ("assets-ready", "b4-upstream.json", "backing_store.py", "pilot_evaluator.py",
          "scorer-preflight.json", "run_sdar.py", "sdar-dllm.yaml", "frozen.json",
          "score_sdar.py", "manifest.json", "manifest-summary.json", "launch.sh", "stage_hot.py"):
    shutil.copy2(T / f, N / f)
shutil.copytree(T / "overlay", N / "overlay", symlinks=True)


def sub(p, old, new):
    s = p.read_text()
    assert s.count(old) == 1, (str(p), old[:80], s.count(old))
    p.write_text(s.replace(old, new, 1))


# 1. Patch executor.py: add optional lam_t4 for T == BLOCK
ex = N / "overlay/sglang/srt/layers/moe/paged_experts/executor.py"
sub(
    ex,
    "                commit_exact=False, commit_weight=1.0):",
    "                commit_exact=False, commit_weight=1.0, lam_t4=None):",
)
sub(
    ex,
    '    threshold = lam * native_sum if mode == "lam" else 0.0   # cap: no price cutoff, only the budget',
    '    eff_lam = lam_t4 if (lam_t4 is not None and T == BLOCK) else lam\n'
    '    threshold = eff_lam * native_sum if mode == "lam" else 0.0   # cap: no price cutoff, only the budget',
)
sub(
    ex,
    '''                    commit_exact=os.environ.get("SDAR_LAMBDA_COMMIT_EXACT") == "1",
                    commit_weight=float(os.environ.get("SDAR_LAMBDA_COMMIT_WEIGHT", "1.0")),
                )''',
    '''                    commit_exact=os.environ.get("SDAR_LAMBDA_COMMIT_EXACT") == "1",
                    commit_weight=float(os.environ.get("SDAR_LAMBDA_COMMIT_WEIGHT", "1.0")),
                    lam_t4=(float(os.environ["SDAR_BOUNDARY_SWAP_LAMBDA_T4"])
                            if os.environ.get("SDAR_BOUNDARY_SWAP_LAMBDA_T4") else None),
                )''',
)
compile(ex.read_text(), str(ex), "exec")

# 2. Patch run_sdar.py to audit price_t4
rs = N / "run_sdar.py"
sub(
    rs,
    '''        "price": float(os.environ["SDAR_BOUNDARY_SWAP_LAMBDA"]),
        "commit_exact": os.environ.get("SDAR_LAMBDA_COMMIT_EXACT") == "1",''',
    '''        "price": float(os.environ["SDAR_BOUNDARY_SWAP_LAMBDA"]),
        "price_t4": float(os.environ["SDAR_BOUNDARY_SWAP_LAMBDA_T4"]),
        "commit_exact": os.environ.get("SDAR_LAMBDA_COMMIT_EXACT") == "1",''',
)
compile(rs.read_text(), str(rs), "exec")

# 3. Update frozen.json, score_sdar.py, launch.sh
fr = json.loads((N / "frozen.json").read_text())
assert fr["threshold"] == 0.85
fr["workers"] = 4
fr["routing"]["price"] = 0.018
fr["routing"]["price_t4"] = 0.010
fr["routing"]["commit_exact"] = False
fr["routing"]["commit_weight"] = 4.0
(N / "frozen.json").write_text(json.dumps(fr, indent=2) + "\n")

sub(N / "score_sdar.py",
    'abbr = "sdar-b4-lam020-cw4-th085-dsw-pinned-32"',
    'abbr = "sdar-b4-t8w4lam018-t4lam010-th085-dsw-pinned-32"')

sub(N / "launch.sh",
    "export SDAR_BOUNDARY_SWAP_LAMBDA=0.020 SDAR_TRACE_ROUTES=0\n"
    "export SDAR_LAMBDA_COMMIT_EXACT=0 SDAR_LAMBDA_COMMIT_WEIGHT=4.0\n",
    "export SDAR_BOUNDARY_SWAP_LAMBDA=0.018 SDAR_BOUNDARY_SWAP_LAMBDA_T4=0.010 SDAR_TRACE_ROUTES=0\n"
    "export SDAR_LAMBDA_COMMIT_EXACT=0 SDAR_LAMBDA_COMMIT_WEIGHT=4.0\n")
sub(N / "launch.sh",
    "mapfile -t gpus < <(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n '3,4p')\n",
    "mapfile -t gpus < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)\n")
sub(N / "launch.sh",
    """test "$(grep -c 'A100-SXM4-80GB' "$run/gpus.csv")" -ge "$expected_gpus\"""",
    """test "$(grep -c 'A100-SXM4-80GB' "$run/gpus.csv")" -eq "$expected_gpus\"""")
sub(N / "launch.sh",
    "sdar-b4-lam020-cw4-th085-code2-XXXXXX",
    "sdar-b4-t8w4lam018-t4lam010-th085-code2-XXXXXX")

print("PREPARED", N.name)

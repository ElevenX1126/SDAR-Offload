import hashlib
import json
import os
import shutil
import time
from pathlib import Path

SRC_3BENCH = Path("/path/to/sdar-a100/runs/sdar-b4-noswap-th085-32-pinned-3bench-dsw-4gpu-20261221-233223")
SRC_G4 = Path("/path/to/sdar-a100/runs/sdar-b4-t8w2lam010-t4lam018-ls071509-th085-32-pinned-code2-dsw-4gpu-20261222-125135")
TS = time.strftime("%Y%m%d-%H%M%S")
DST = Path(f"/path/to/sdar-a100/runs/sdar-b4-g4-w2-t4018-ls071509-th085-32-pinned-3bench-dsw-4gpu-{TS}")
DST.mkdir(parents=True, exist_ok=False)

SKIP_PREFIXES = (
    "gpu", "run.exit", "launch.log", "runtime-sha256.log", "storage.log",
    "model-stage.log", "generation-finished", "scoring-finished", "summary.json",
    "score-", "eval", "predictions", "results", "opencompass", "overlay", "run_sdar.py",
)

# 1. Copy 3bench skeleton (manifest, scorer, yaml, launch.sh, etc.)
for item in SRC_3BENCH.iterdir():
    if any(item.name.startswith(p) for p in SKIP_PREFIXES):
        continue
    target = DST / item.name
    if item.is_dir():
        shutil.copytree(item, target)
    else:
        shutil.copy2(item, target)

# 2. Copy bit-identical G4 overlay and audited run_sdar.py
shutil.copytree(SRC_G4 / "overlay", DST / "overlay")
shutil.copy2(SRC_G4 / "run_sdar.py", DST / "run_sdar.py")

# 3. Update frozen.json routing to exact G4 routing
frozen = json.loads((DST / "frozen.json").read_text())
g4_frozen = json.loads((SRC_G4 / "frozen.json").read_text())
frozen["routing"] = g4_frozen["routing"]
(DST / "frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")

# 4. Update launch.sh env exports to exact G4
sh = (DST / "launch.sh").read_text()
old_env = """unset SDAR_BOUNDARY_SWAP SDAR_BOUNDARY_SWAP_DENOISE SDAR_BOUNDARY_SWAP_IMPL SDAR_BOUNDARY_SWAP_ALPHA
unset SDAR_BOUNDARY_SWAP_LAMBDA SDAR_BOUNDARY_SWAP_CAP SDAR_BOUNDARY_SWAP_UNDO SDAR_SWAP_DRYRUN SDAR_SWAP_LOG SDAR_SWAP_TIMING
export SDAR_TRACE_ROUTES=0"""
new_env = """unset SDAR_BOUNDARY_SWAP_DENOISE SDAR_BOUNDARY_SWAP_ALPHA SDAR_BOUNDARY_SWAP_CAP SDAR_BOUNDARY_SWAP_UNDO
unset SDAR_SWAP_DRYRUN SDAR_SWAP_LOG SDAR_SWAP_TIMING
export SDAR_BOUNDARY_SWAP=lam SDAR_BOUNDARY_SWAP_IMPL=greedy
export SDAR_BOUNDARY_SWAP_LAMBDA=0.010 SDAR_BOUNDARY_SWAP_LAMBDA_T4=0.018 SDAR_TRACE_ROUTES=0
export SDAR_LAMBDA_COMMIT_EXACT=0 SDAR_LAMBDA_COMMIT_WEIGHT=2.0
export SDAR_LAYER_LAMBDA_SCALE="0-7:0.7,8-39:1.5,40-47:0.9\""""
assert old_env in sh, "old_env block not found in 3bench launch.sh"
sh = sh.replace(old_env, new_env, 1)
sh = sh.replace(
    "hot=$(mktemp -d /dev/shm/sdar-b4-noswap-th085-3bench-XXXXXX)",
    "hot=$(mktemp -d /dev/shm/sdar-b4-g4-w2-t4018-ls071509-3bench-XXXXXX)",
)
(DST / "launch.sh").write_text(sh)
os.chmod(DST / "launch.sh", 0o755)

# 5. Recompute source-sha256.txt
old_lines = (DST / "source-sha256.txt").read_text().splitlines()
new_lines = []
for line in old_lines:
    if not line.strip():
        continue
    _, rel = line.split(None, 1)
    rel = rel.lstrip("*")
    p = DST / rel
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    new_lines.append(f"{h}  {rel}")
(DST / "source-sha256.txt").write_text("\n".join(new_lines) + "\n")

print("RUN=" + str(DST))

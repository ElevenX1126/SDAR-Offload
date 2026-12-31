import hashlib
import json
import os
import shutil
import time
from pathlib import Path

src = Path("/path/to/sdar-a100/runs/sdar-b4-cw2-lam010-th085-32-pinned-code2-dsw-4gpu-20261221-160056")
ts = time.strftime("%Y%m%d-%H%M%S")
dst = Path(f"/path/to/sdar-a100/runs/sdar-b4-lam012-th085-32-pinned-code2-dsw-4gpu-{ts}")
dst.mkdir(parents=True, exist_ok=False)

# Copy all setup files and overlay (skip runtime outputs from previous run)
skip_prefixes = ("gpu", "run.exit", "launch.log", "runtime-sha256.log", "storage.log",
                 "model-stage.log", "generation-finished", "scoring-finished", "summary.json",
                 "score-", "eval", "predictions", "results", "opencompass")
for item in src.iterdir():
    if any(item.name.startswith(p) for p in skip_prefixes):
        continue
    target = dst / item.name
    if item.is_dir():
        shutil.copytree(item, target)
    else:
        shutil.copy2(item, target)

# Update frozen.json
frozen = json.loads((dst / "frozen.json").read_text())
frozen["routing"]["price"] = 0.012
frozen["routing"]["price_t4"] = 0.012
frozen["routing"]["commit_weight"] = 1.0
frozen["routing"]["commit_exact"] = False
(dst / "frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")

# Update launch.sh
sh = (dst / "launch.sh").read_text()
sh = sh.replace(
    "export SDAR_BOUNDARY_SWAP_LAMBDA=0.010 SDAR_BOUNDARY_SWAP_LAMBDA_T4=0.010 SDAR_TRACE_ROUTES=0",
    "export SDAR_BOUNDARY_SWAP_LAMBDA=0.012 SDAR_BOUNDARY_SWAP_LAMBDA_T4=0.012 SDAR_TRACE_ROUTES=0",
)
sh = sh.replace(
    "export SDAR_LAMBDA_COMMIT_EXACT=0 SDAR_LAMBDA_COMMIT_WEIGHT=2.0",
    "export SDAR_LAMBDA_COMMIT_EXACT=0 SDAR_LAMBDA_COMMIT_WEIGHT=1.0",
)
sh = sh.replace(
    "hot=$(mktemp -d /dev/shm/sdar-b4-cw2-lam010-th085-code2-XXXXXX)",
    "hot=$(mktemp -d /dev/shm/sdar-b4-lam012-th085-code2-XXXXXX)",
)
assert "SDAR_BOUNDARY_SWAP_LAMBDA=0.012" in sh
assert "SDAR_LAMBDA_COMMIT_WEIGHT=1.0" in sh
(dst / "launch.sh").write_text(sh)
os.chmod(dst / "launch.sh", 0o755)

# Recompute source-sha256.txt preserving exact file list
old_lines = (dst / "source-sha256.txt").read_text().splitlines()
new_lines = []
for line in old_lines:
    if not line.strip():
        continue
    _, rel = line.split(None, 1)
    rel = rel.lstrip("*")
    p = dst / rel
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    new_lines.append(f"{h}  {rel}")
(dst / "source-sha256.txt").write_text("\n".join(new_lines) + "\n")

print(str(dst))

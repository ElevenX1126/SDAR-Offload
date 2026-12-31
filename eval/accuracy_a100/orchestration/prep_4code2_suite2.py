import hashlib
import json
import os
import shutil
import time
from pathlib import Path

SRC = Path("/path/to/sdar-a100/runs/sdar-b4-t8w2lam010-t4lam018-ls071509-th085-32-pinned-code2-dsw-4gpu-20261222-125135")
TS = time.strftime("%Y%m%d-%H%M%S")

SPECS = [
    ("n1-w2-t4018-ls651485", 2.0, 0.010, 0.018, "0-7:0.65,8-39:1.4,40-47:0.85"),
    ("n2-w2-t4012-ls071509", 2.0, 0.010, 0.012, "0-7:0.7,8-39:1.5,40-47:0.9"),
    ("n3-w2p5-t4018-ls071509", 2.5, 0.010, 0.018, "0-7:0.7,8-39:1.5,40-47:0.9"),
    ("n4-w2-t4015-ls05071408", 2.0, 0.010, 0.015, "0-3:0.5,4-7:0.7,8-39:1.4,40-47:0.8"),
]

SKIP_PREFIXES = (
    "gpu", "run.exit", "launch.log", "runtime-sha256.log", "storage.log",
    "model-stage.log", "generation-finished", "scoring-finished", "summary.json",
    "score-", "eval", "predictions", "results", "opencompass",
)

created = []
for tag, cw, l8, l4, lscale in SPECS:
    dst = Path(f"/path/to/sdar-a100/runs/sdar-b4-{tag}-th085-32-pinned-code2-dsw-4gpu-{TS}")
    dst.mkdir(parents=True, exist_ok=False)
    for item in SRC.iterdir():
        if any(item.name.startswith(p) for p in SKIP_PREFIXES):
            continue
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)

    # Update frozen.json
    frozen = json.loads((dst / "frozen.json").read_text())
    frozen["routing"]["price"] = l8
    frozen["routing"]["price_t4"] = l4
    frozen["routing"]["commit_weight"] = cw
    frozen["routing"]["commit_exact"] = False
    frozen["routing"]["layer_lambda_scale"] = lscale
    (dst / "frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")

    # Update launch.sh
    sh = (dst / "launch.sh").read_text()
    sh = sh.replace(
        "export SDAR_BOUNDARY_SWAP_LAMBDA=0.010 SDAR_BOUNDARY_SWAP_LAMBDA_T4=0.018 SDAR_TRACE_ROUTES=0",
        f"export SDAR_BOUNDARY_SWAP_LAMBDA={l8:.3f} SDAR_BOUNDARY_SWAP_LAMBDA_T4={l4:.3f} SDAR_TRACE_ROUTES=0",
    )
    sh = sh.replace(
        "export SDAR_LAMBDA_COMMIT_EXACT=0 SDAR_LAMBDA_COMMIT_WEIGHT=2.0",
        f"export SDAR_LAMBDA_COMMIT_EXACT=0 SDAR_LAMBDA_COMMIT_WEIGHT={cw:.1f}",
    )
    sh = sh.replace(
        'export SDAR_LAYER_LAMBDA_SCALE="0-7:0.7,8-39:1.5,40-47:0.9"',
        f'export SDAR_LAYER_LAMBDA_SCALE="{lscale}"',
    )
    sh = sh.replace(
        "hot=$(mktemp -d /dev/shm/sdar-b4-t8w2lam010-t4lam018-ls071509-th085-XXXXXX)",
        f"hot=$(mktemp -d /dev/shm/sdar-b4-{tag}-th085-XXXXXX)",
    )
    assert f'SDAR_LAYER_LAMBDA_SCALE="{lscale}"' in sh, f"lscale replace failed for {tag}"
    assert f"SDAR_LAMBDA_COMMIT_WEIGHT={cw:.1f}" in sh, f"cw replace failed for {tag}"
    assert f"SDAR_BOUNDARY_SWAP_LAMBDA_T4={l4:.3f}" in sh, f"l4 replace failed for {tag}"
    (dst / "launch.sh").write_text(sh)
    os.chmod(dst / "launch.sh", 0o755)

    # Recompute source-sha256.txt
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
    created.append(str(dst))

# Unit test 4-segment layer scale parsing on N4
test_ex = Path(created[3]) / "overlay/sglang/srt/layers/moe/paged_experts/executor.py"
ns = {"os": os}
code = test_ex.read_text()
start = code.index("_LAYER_SCALE_CACHE = (None, None)")
end = code.index("def greedy_swap(")
exec(code[start:end], ns)
os.environ["SDAR_LAYER_LAMBDA_SCALE"] = "0-3:0.5,4-7:0.7,8-39:1.4,40-47:0.8"
assert ns["_layer_lambda_scale"](0) == 0.5
assert ns["_layer_lambda_scale"](3) == 0.5
assert ns["_layer_lambda_scale"](4) == 0.7
assert ns["_layer_lambda_scale"](7) == 0.7
assert ns["_layer_lambda_scale"](8) == 1.4
assert ns["_layer_lambda_scale"](39) == 1.4
assert ns["_layer_lambda_scale"](40) == 0.8
assert ns["_layer_lambda_scale"](47) == 0.8
print("N1_N4_UNIT_TEST_OK")

suite_sh = Path(f"/path/to/sdar-a100/analysis/run_4code2_suite2_{TS}.sh")
suite_log = Path(f"/path/to/sdar-a100/analysis/run_4code2_suite2_{TS}.log")
lines = [
    "#!/bin/bash",
    "set -euo pipefail",
    f'LOG="{suite_log}"',
    'echo "$(date -Is) SUITE2_START" | tee -a "$LOG"',
]
for d in created:
    lines.append(f'echo "$(date -Is) START {d}" | tee -a "$LOG"')
    lines.append(f'(cd "{d}" && bash launch.sh > launch.log 2>&1)')
    lines.append(f'python3 -c \'import json; s=json.load(open("{d}/summary.json"))["results"]; print("SCORE {Path(d).name}: HE=%.2f MBPP=%.2f AVG=%.2f" % (s["humaneval"]["score"], s["mbpp"]["score"], (s["humaneval"]["score"]+s["mbpp"]["score"])/2))\' | tee -a "$LOG"')
lines.append('echo "$(date -Is) SUITE2_DONE" | tee -a "$LOG"')
suite_sh.write_text("\n".join(lines) + "\n")
os.chmod(suite_sh, 0o755)
print("SUITE_SH=" + str(suite_sh))
print("SUITE_LOG=" + str(suite_log))
for d in created:
    print("RUN=" + d)

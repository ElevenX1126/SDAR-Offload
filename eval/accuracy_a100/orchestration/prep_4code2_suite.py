import hashlib
import json
import os
import shutil
import time
from pathlib import Path

SRC = Path("/path/to/sdar-a100/runs/sdar-b4-cw2-lam010-th085-32-pinned-code2-dsw-4gpu-20261221-160056")
TS = time.strftime("%Y%m%d-%H%M%S")

SPECS = [
    ("t8w3lam010-t4lam020", 3.0, 0.010, 0.020, ""),
    ("cw3-lam010-ls081410", 3.0, 0.010, 0.010, "0-7:0.8,8-39:1.4,40-47:1.0"),
    ("t8w3lam010-t4lam020-ls081610", 3.0, 0.010, 0.020, "0-7:0.8,8-39:1.6,40-47:1.0"),
    ("t8w2lam010-t4lam018-ls071509", 2.0, 0.010, 0.018, "0-7:0.7,8-39:1.5,40-47:0.9"),
]

SKIP_PREFIXES = (
    "gpu", "run.exit", "launch.log", "runtime-sha256.log", "storage.log",
    "model-stage.log", "generation-finished", "scoring-finished", "summary.json",
    "score-", "eval", "predictions", "results", "opencompass",
)

HELPER_CODE = '''
_LAYER_SCALE_CACHE = (None, None)


def _layer_lambda_scale(layer_id: int) -> float:
    global _LAYER_SCALE_CACHE
    spec = os.environ.get("SDAR_LAYER_LAMBDA_SCALE", "").strip()
    if not spec:
        return 1.0
    if _LAYER_SCALE_CACHE[0] != spec:
        table = {}
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            rng, val = part.split(":")
            scale = float(val)
            if "-" in rng:
                lo, hi = map(int, rng.split("-"))
                for i in range(lo, hi + 1):
                    table[i] = scale
            else:
                table[int(rng)] = scale
        _LAYER_SCALE_CACHE = (spec, table)
    return _LAYER_SCALE_CACHE[1].get(layer_id, 1.0)
'''

OLD_CALL = '''            if mode in ("lam", "cap"):
                new_ids, new_weights = greedy_swap(
                    topk_ids, topk_weights, logits, resident, mode,
                    lam=float(os.environ.get("SDAR_BOUNDARY_SWAP_LAMBDA", "0.01")),
                    cap=int(os.environ.get("SDAR_BOUNDARY_SWAP_CAP", "2")),
                    commit_exact=os.environ.get("SDAR_LAMBDA_COMMIT_EXACT") == "1",
                    commit_weight=float(os.environ.get("SDAR_LAMBDA_COMMIT_WEIGHT", "1.0")),
                    lam_t4=(float(os.environ["SDAR_BOUNDARY_SWAP_LAMBDA_T4"])
                            if os.environ.get("SDAR_BOUNDARY_SWAP_LAMBDA_T4") else None),
                )'''

NEW_CALL = '''            if mode in ("lam", "cap"):
                _lscale = _layer_lambda_scale(layer.layer_id)
                _base_lam = float(os.environ.get("SDAR_BOUNDARY_SWAP_LAMBDA", "0.01"))
                _raw_t4 = os.environ.get("SDAR_BOUNDARY_SWAP_LAMBDA_T4")
                new_ids, new_weights = greedy_swap(
                    topk_ids, topk_weights, logits, resident, mode,
                    lam=_base_lam * _lscale,
                    cap=int(os.environ.get("SDAR_BOUNDARY_SWAP_CAP", "2")),
                    commit_exact=os.environ.get("SDAR_LAMBDA_COMMIT_EXACT") == "1",
                    commit_weight=float(os.environ.get("SDAR_LAMBDA_COMMIT_WEIGHT", "1.0")),
                    lam_t4=(float(_raw_t4) * _lscale if _raw_t4 else None),
                )'''

OLD_RUN_ROUTING = '''        "commit_exact": os.environ.get("SDAR_LAMBDA_COMMIT_EXACT") == "1",
        "commit_weight": float(os.environ.get("SDAR_LAMBDA_COMMIT_WEIGHT", "1.0")),
    }'''

NEW_RUN_ROUTING = '''        "commit_exact": os.environ.get("SDAR_LAMBDA_COMMIT_EXACT") == "1",
        "commit_weight": float(os.environ.get("SDAR_LAMBDA_COMMIT_WEIGHT", "1.0")),
        "layer_lambda_scale": os.environ.get("SDAR_LAYER_LAMBDA_SCALE", ""),
    }'''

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

    # Patch executor.py if layer scale is used (or patch uniformly for clean audit)
    ex_p = dst / "overlay/sglang/srt/layers/moe/paged_experts/executor.py"
    ex_txt = ex_p.read_text()
    assert OLD_CALL in ex_txt, f"OLD_CALL not found in {ex_p}"
    ex_txt = ex_txt.replace("_LAST_DECISION: dict = {}", "_LAST_DECISION: dict = {}" + HELPER_CODE, 1)
    ex_txt = ex_txt.replace(OLD_CALL, NEW_CALL, 1)
    ex_p.write_text(ex_txt)

    # Patch run_sdar.py to audit layer_lambda_scale
    rs_p = dst / "run_sdar.py"
    rs_txt = rs_p.read_text()
    assert OLD_RUN_ROUTING in rs_txt, f"OLD_RUN_ROUTING not found in {rs_p}"
    rs_txt = rs_txt.replace(OLD_RUN_ROUTING, NEW_RUN_ROUTING, 1)
    rs_p.write_text(rs_txt)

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
        "export SDAR_BOUNDARY_SWAP_LAMBDA=0.010 SDAR_BOUNDARY_SWAP_LAMBDA_T4=0.010 SDAR_TRACE_ROUTES=0",
        f"export SDAR_BOUNDARY_SWAP_LAMBDA={l8:.3f} SDAR_BOUNDARY_SWAP_LAMBDA_T4={l4:.3f} SDAR_TRACE_ROUTES=0",
    )
    sh = sh.replace(
        "export SDAR_LAMBDA_COMMIT_EXACT=0 SDAR_LAMBDA_COMMIT_WEIGHT=2.0",
        f"export SDAR_LAMBDA_COMMIT_EXACT=0 SDAR_LAMBDA_COMMIT_WEIGHT={cw:.1f}\nexport SDAR_LAYER_LAMBDA_SCALE=\"{lscale}\"",
    )
    sh = sh.replace(
        "hot=$(mktemp -d /dev/shm/sdar-b4-cw2-lam010-th085-code2-XXXXXX)",
        f"hot=$(mktemp -d /dev/shm/sdar-b4-{tag}-th085-XXXXXX)",
    )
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

# Quick unit test of _layer_lambda_scale from the first patched executor.py
import importlib.util
test_ex = Path(created[1]) / "overlay/sglang/srt/layers/moe/paged_experts/executor.py"
ns = {"os": os}
code = test_ex.read_text()
# Extract only helper function for clean zero-import test
start = code.index("_LAYER_SCALE_CACHE = (None, None)")
end = code.index("def greedy_swap(")
exec(code[start:end], ns)
os.environ["SDAR_LAYER_LAMBDA_SCALE"] = ""
assert ns["_layer_lambda_scale"](0) == 1.0 and ns["_layer_lambda_scale"](47) == 1.0
os.environ["SDAR_LAYER_LAMBDA_SCALE"] = "0-7:0.8,8-39:1.4,40-47:1.0"
assert ns["_layer_lambda_scale"](0) == 0.8
assert ns["_layer_lambda_scale"](7) == 0.8
assert ns["_layer_lambda_scale"](8) == 1.4
assert ns["_layer_lambda_scale"](39) == 1.4
assert ns["_layer_lambda_scale"](40) == 1.0
assert ns["_layer_lambda_scale"](47) == 1.0
print("LAYER_SCALE_UNIT_TEST_OK")

# Write master sequential runner script
suite_sh = Path(f"/path/to/sdar-a100/analysis/run_4code2_suite_{TS}.sh")
suite_log = Path(f"/path/to/sdar-a100/analysis/run_4code2_suite_{TS}.log")
lines = [
    "#!/bin/bash",
    "set -euo pipefail",
    f'LOG="{suite_log}"',
    'echo "$(date -Is) SUITE_START" | tee -a "$LOG"',
]
for d in created:
    lines.append(f'echo "$(date -Is) START {d}" | tee -a "$LOG"')
    lines.append(f'(cd "{d}" && bash launch.sh > launch.log 2>&1)')
    lines.append(f'python3 -c \'import json; s=json.load(open("{d}/summary.json"))["results"]; print("SCORE {Path(d).name}: HE=%.2f MBPP=%.2f AVG=%.2f" % (s["humaneval"]["score"], s["mbpp"]["score"], (s["humaneval"]["score"]+s["mbpp"]["score"])/2))\' | tee -a "$LOG"')
lines.append('echo "$(date -Is) SUITE_DONE" | tee -a "$LOG"')
suite_sh.write_text("\n".join(lines) + "\n")
os.chmod(suite_sh, 0o755)
print("SUITE_SH=" + str(suite_sh))
print("SUITE_LOG=" + str(suite_log))
for d in created:
    print("RUN=" + d)

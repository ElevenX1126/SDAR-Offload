import hashlib
import json
import os
import shutil
import time
from pathlib import Path

SRC_6BENCH = Path("/path/to/sdar-a100/runs/sdar-b4-lam010-th08-32-pinned-6bench-3gpu-cpu4-rep2-20261215-102252")
SRC_G4_3B = Path("/path/to/sdar-a100/runs/sdar-b4-g4-w2-t4018-ls071509-th085-32-pinned-3bench-dsw-4gpu-20261222-154118")
TS = time.strftime("%Y%m%d-%H%M%S")

# Build pure MMLU manifest (14,042 items across 57 subjects) from official 6-bench manifest
full_m = json.loads((SRC_6BENCH / "manifest.json").read_text())
mmlu_items = [it for it in full_m["items"] if it.get("benchmark") == "mmlu"]
assert len(mmlu_items) == 14042, f"Expected 14042 MMLU items, got {len(mmlu_items)}"
subjects = sorted({it["dataset_abbr"] for it in mmlu_items})
assert len(subjects) == 57, f"Expected 57 MMLU subjects, got {len(subjects)}"

mmlu_manifest = {k: v for k, v in full_m.items() if k != "items"}
if "pilot" in mmlu_manifest:
    mmlu_manifest["pilot"] = []
mmlu_manifest["items"] = mmlu_items
mmlu_bytes = (json.dumps(mmlu_manifest, ensure_ascii=False) + "\n").encode("utf-8")
mmlu_sha256 = hashlib.sha256(mmlu_bytes).hexdigest()

SPECS = [
    ("g4-w2-t4018-ls071509", 2.0, 0.010, 0.018, "0-7:0.7,8-39:1.5,40-47:0.9"),
    ("cw3-lam010", 3.0, 0.010, 0.010, ""),
]

SKIP_PREFIXES = (
    "gpu", "run.exit", "launch.log", "runtime-sha256.log", "storage.log",
    "model-stage.log", "generation-finished", "scoring-finished", "summary.json",
    "score-", "eval", "predictions", "results", "opencompass", "generation-anomalies.json",
)

created = []
for tag, cw, l8, l4, lscale in SPECS:
    dst = Path(f"/path/to/sdar-a100/runs/sdar-b4-{tag}-th085-32-pinned-mmlu-dsw-4gpu-{TS}")
    dst.mkdir(parents=True, exist_ok=False)
    for item in SRC_G4_3B.iterdir():
        if any(item.name.startswith(p) for p in SKIP_PREFIXES):
            continue
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)

    # Write pure MMLU manifest.json
    (dst / "manifest.json").write_bytes(mmlu_bytes)

    # Update score_sdar.py for 57 MMLU subjects
    sc_p = dst / "score_sdar.py"
    sc_txt = sc_p.read_text()
    assert "assert len(datasets) == 3" in sc_txt
    sc_txt = sc_txt.replace("assert len(datasets) == 3", "assert len(datasets) == 57", 1)
    sc_txt = sc_txt.replace(
        'abbr = "sdar-b4-noswap-th085-3bench-dsw-pinned-32"',
        f'abbr = "sdar-b4-{tag}-th085-mmlu-dsw-pinned-32"',
        1,
    )
    sc_p.write_text(sc_txt)

    # Update frozen.json
    frozen = json.loads((dst / "frozen.json").read_text())
    frozen["manifest_sha256"] = mmlu_sha256
    frozen["routing"] = {
        "mode": "lam",
        "fused": True,
        "ordinary_denoise": True,
        "implementation": "greedy",
        "price": l8,
        "price_t4": l4,
        "commit_exact": False,
        "commit_weight": cw,
        "layer_lambda_scale": lscale,
    }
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
        "hot=$(mktemp -d /dev/shm/sdar-b4-g4-w2-t4018-ls071509-3bench-XXXXXX)",
        f"hot=$(mktemp -d /dev/shm/sdar-b4-{tag}-mmlu-XXXXXX)",
    )
    assert f'SDAR_LAYER_LAMBDA_SCALE="{lscale}"' in sh
    assert f"SDAR_LAMBDA_COMMIT_WEIGHT={cw:.1f}" in sh
    assert f"SDAR_BOUNDARY_SWAP_LAMBDA_T4={l4:.3f}" in sh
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

suite_sh = Path(f"/path/to/sdar-a100/analysis/run_mmlu_pair_{TS}.sh")
suite_log = Path(f"/path/to/sdar-a100/analysis/run_mmlu_pair_{TS}.log")
lines = [
    "#!/bin/bash",
    "set -euo pipefail",
    f'LOG="{suite_log}"',
    'echo "$(date -Is) MMLU_PAIR_START" | tee -a "$LOG"',
]
for d in created:
    lines.append(f'echo "$(date -Is) START {d}" | tee -a "$LOG"')
    lines.append(f'(cd "{d}" && bash launch.sh > launch.log 2>&1)')
    lines.append(f'python3 -c \'import json; s=json.load(open("{d}/summary.json"))["results"]["mmlu"]; print("SCORE {Path(d).name}: MMLU=%.2f (n=%d, ls=%d)" % (s["score"], s["requests"], s["length_stops"]))\' | tee -a "$LOG"')
lines.append('echo "$(date -Is) MMLU_PAIR_DONE" | tee -a "$LOG"')
suite_sh.write_text("\n".join(lines) + "\n")
os.chmod(suite_sh, 0o755)

print("MMLU_PREP_OK items=14042 subjects=57")
print("SUITE_SH=" + str(suite_sh))
print("SUITE_LOG=" + str(suite_log))
for d in created:
    print("RUN=" + d)

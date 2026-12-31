import hashlib
import json
import os
import shutil
import time
from pathlib import Path

SRC = Path("/path/to/sdar-a100/runs/sdar-b4-t8w2lam010-t4lam018-ls071509-th085-32-pinned-code2-dsw-4gpu-20261222-125135")
TS = time.strftime("%Y%m%d-%H%M%S")
LSCALE = "0-7:0.7,8-39:1.5,40-47:0.9"

SPECS = [
    ("u1-w2-lam012-ls071509", 2.0, 0.012, False),
    ("u2-w2-lam011-ls071509", 2.0, 0.011, False),
    ("u3-w2-lam010-ls071509", 2.0, 0.010, False),
    ("u4-wnorm-w2-lam008-ls071509", 2.0, 0.008, True),
]

SKIP_PREFIXES = (
    "gpu", "run.exit", "launch.log", "runtime-sha256.log", "storage.log",
    "model-stage.log", "generation-finished", "scoring-finished", "summary.json",
    "score-", "eval", "predictions", "results", "opencompass", "generation-anomalies.json",
)

OLD_SIG = """def greedy_swap(topk_ids, topk_weights, logits, resident, mode, lam=0.01, cap=2, max_step=16,
                commit_exact=False, commit_weight=1.0, lam_t4=None):"""
NEW_SIG = """def greedy_swap(topk_ids, topk_weights, logits, resident, mode, lam=0.01, cap=2, max_step=16,
                commit_exact=False, commit_weight=1.0, lam_t4=None, weight_nsum=False):"""

OLD_ELSE = """    else:
        native_sum = float(sum(sc[t, sorted(Ns[t])].sum() for t in range(T) if Ns[t]))
        cands = sorted(set().union(*Ns) - resident) if any(Ns) else []
        sc_act = sc
        if mode == "lam" and T == 2 * BLOCK and commit_weight != 1.0:
            row_w = torch.tensor([float(commit_weight)] * BLOCK + [1.0] * BLOCK, dtype=sc.dtype)
        else:
            row_w = None"""

NEW_ELSE = """    else:
        cands = sorted(set().union(*Ns) - resident) if any(Ns) else []
        sc_act = sc
        if mode == "lam" and T == 2 * BLOCK and commit_weight != 1.0:
            row_w = torch.tensor([float(commit_weight)] * BLOCK + [1.0] * BLOCK, dtype=sc.dtype)
        else:
            row_w = None
        if weight_nsum and row_w is not None:
            native_sum = float(sum(float(row_w[t]) * float(sc[t, sorted(Ns[t])].sum()) for t in range(T) if Ns[t]))
        else:
            native_sum = float(sum(sc[t, sorted(Ns[t])].sum() for t in range(T) if Ns[t]))"""

OLD_CALL = """                    lam_t4=(float(_raw_t4) * _lscale if _raw_t4 else None),
                )"""
NEW_CALL = """                    lam_t4=(float(_raw_t4) * _lscale if _raw_t4 else None),
                    weight_nsum=os.environ.get("SDAR_LAMBDA_WEIGHT_NSUM") == "1",
                )"""

OLD_ROUTING = """        "layer_lambda_scale": os.environ.get("SDAR_LAYER_LAMBDA_SCALE", ""),
    }"""
NEW_ROUTING = """        "layer_lambda_scale": os.environ.get("SDAR_LAYER_LAMBDA_SCALE", ""),
        "weight_nsum": os.environ.get("SDAR_LAMBDA_WEIGHT_NSUM") == "1",
    }"""

created = []
for tag, cw, lam, wnsum in SPECS:
    dst = Path(f"/path/to/sdar-a100/runs/sdar-b4-{tag}-th085-32-pinned-code2-dsw-5gpu-{TS}")
    dst.mkdir(parents=True, exist_ok=False)
    for item in SRC.iterdir():
        if any(item.name.startswith(p) for p in SKIP_PREFIXES):
            continue
        target = dst / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)

    # Patch executor.py
    ex_p = dst / "overlay/sglang/srt/layers/moe/paged_experts/executor.py"
    ex_txt = ex_p.read_text()
    assert OLD_SIG in ex_txt and OLD_ELSE in ex_txt and OLD_CALL in ex_txt
    ex_txt = ex_txt.replace(OLD_SIG, NEW_SIG, 1)
    ex_txt = ex_txt.replace(OLD_ELSE, NEW_ELSE, 1)
    ex_txt = ex_txt.replace(OLD_CALL, NEW_CALL, 1)
    ex_p.write_text(ex_txt)

    # Patch run_sdar.py
    rs_p = dst / "run_sdar.py"
    rs_txt = rs_p.read_text()
    assert OLD_ROUTING in rs_txt
    rs_txt = rs_txt.replace(OLD_ROUTING, NEW_ROUTING, 1)
    rs_p.write_text(rs_txt)

    # Update frozen.json (workers=5!)
    frozen = json.loads((dst / "frozen.json").read_text())
    frozen["workers"] = 5
    frozen["routing"] = {
        "mode": "lam",
        "fused": True,
        "ordinary_denoise": True,
        "implementation": "greedy",
        "price": lam,
        "price_t4": lam,
        "commit_exact": False,
        "commit_weight": cw,
        "layer_lambda_scale": LSCALE,
        "weight_nsum": wnsum,
    }
    (dst / "frozen.json").write_text(json.dumps(frozen, indent=2) + "\n")

    # Update launch.sh
    sh = (dst / "launch.sh").read_text()
    sh = sh.replace(
        "export SDAR_BOUNDARY_SWAP_LAMBDA=0.010 SDAR_BOUNDARY_SWAP_LAMBDA_T4=0.018 SDAR_TRACE_ROUTES=0",
        f"export SDAR_BOUNDARY_SWAP_LAMBDA={lam:.3f} SDAR_BOUNDARY_SWAP_LAMBDA_T4={lam:.3f} SDAR_TRACE_ROUTES=0",
    )
    sh = sh.replace(
        "export SDAR_LAMBDA_COMMIT_EXACT=0 SDAR_LAMBDA_COMMIT_WEIGHT=2.0",
        f"export SDAR_LAMBDA_COMMIT_EXACT=0 SDAR_LAMBDA_COMMIT_WEIGHT={cw:.1f}\nexport SDAR_LAMBDA_WEIGHT_NSUM={'1' if wnsum else '0'}",
    )
    sh = sh.replace(
        "hot=$(mktemp -d /dev/shm/sdar-b4-t8w2lam010-t4lam018-ls071509-th085-XXXXXX)",
        f"hot=$(mktemp -d /dev/shm/sdar-b4-{tag}-th085-XXXXXX)",
    )
    assert f"SDAR_BOUNDARY_SWAP_LAMBDA={lam:.3f}" in sh
    assert f"SDAR_BOUNDARY_SWAP_LAMBDA_T4={lam:.3f}" in sh
    assert f"SDAR_LAMBDA_WEIGHT_NSUM={'1' if wnsum else '0'}" in sh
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

# Unit test greedy_swap with weight_nsum=True vs False using sglang python
import subprocess
test_code = f"""
import sys, torch
sys.path.insert(0, "{created[3]}/overlay")
from sglang.srt.layers.moe.paged_experts import executor as ex
torch.manual_seed(0)
logits = torch.randn(8, 128)
vals, ids = torch.topk(torch.softmax(logits, dim=-1), 8, dim=-1)
res = set(range(32))
# Verify weighted nsum is strictly larger than unweighted nsum when commit_weight=2.0
ex.greedy_swap(ids, vals, logits, res, "lam", lam=0.01, commit_weight=2.0, weight_nsum=False)
ns_unw = ex._LAST_DECISION["native_sum"]
n_unw = ex._LAST_DECISION["n_chosen"]
ex.greedy_swap(ids, vals, logits, res, "lam", lam=0.01, commit_weight=2.0, weight_nsum=True)
ns_w = ex._LAST_DECISION["native_sum"]
n_w = ex._LAST_DECISION["n_chosen"]
assert ns_w > ns_unw * 1.2, (ns_w, ns_unw)
assert n_w <= n_unw, (n_w, n_unw)
print(f"WEIGHT_NSUM_UNIT_TEST_OK ns_unw={{ns_unw:.4f}} ns_w={{ns_w:.4f}} n_unw={{n_unw}} n_w={{n_w}}")
"""
subprocess.run(["/path/to/sdar-a100/envs/sglang/bin/python", "-c", test_code], check=True)

suite_sh = Path(f"/path/to/sdar-a100/analysis/run_4unified_5gpu_{TS}.sh")
suite_log = Path(f"/path/to/sdar-a100/analysis/run_4unified_5gpu_{TS}.log")
lines = [
    "#!/bin/bash",
    "set -euo pipefail",
    f'LOG="{suite_log}"',
    'echo "$(date -Is) UNIFIED_5GPU_START" | tee -a "$LOG"',
]
for d in created:
    lines.append(f'echo "$(date -Is) START {d}" | tee -a "$LOG"')
    lines.append(f'(cd "{d}" && bash launch.sh > launch.log 2>&1)')
    lines.append(f'python3 -c \'import json; s=json.load(open("{d}/summary.json"))["results"]; print("SCORE {Path(d).name}: HE=%.2f MBPP=%.2f AVG=%.2f" % (s["humaneval"]["score"], s["mbpp"]["score"], (s["humaneval"]["score"]+s["mbpp"]["score"])/2))\' | tee -a "$LOG"')
lines.append('echo "$(date -Is) UNIFIED_5GPU_DONE" | tee -a "$LOG"')
suite_sh.write_text("\n".join(lines) + "\n")
os.chmod(suite_sh, 0o755)
print("SUITE_SH=" + str(suite_sh))
print("SUITE_LOG=" + str(suite_log))
for d in created:
    print("RUN=" + d)

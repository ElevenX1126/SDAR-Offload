"""Per-item comparison of A100 code runs: output identity and pass transitions."""
import collections
import hashlib
import itertools
import json
import sys
from pathlib import Path

ROOT = Path("/path/to/sdar-a100/runs")
RUNS = dict(arg.split("=", 1) for arg in sys.argv[1:])


def scalar(v):
    while isinstance(v, list):
        v = v[0]
    return v


def load(path):
    p = ROOT / path
    outs = {}
    for f in p.glob("gpu*/requests.jsonl"):
        for line in f.open():
            x = json.loads(line)
            outs[x["item_id"]] = x
    res = {}
    for bench, key in (("sanitized_mbpp", "sanitized_mbpp"), ("openai_humaneval", "openai_humaneval")):
        fs = list(p.glob(f"results/*/{bench}.json")) or list(p.glob(f"score-*/results/*/{bench}.json"))
        if not fs:
            continue
        d = json.loads(fs[0].read_text())
        det = d["details"]
        det = [det[str(i)] for i in range(len(det))] if isinstance(det, dict) else det
        ids = sorted((k for k in outs if k.startswith(bench + "/")), key=lambda k: int(k.rsplit("/", 1)[1]))
        if len(ids) != len(det):
            continue
        for k, x in zip(ids, det):
            if "is_correct" in x:
                res[k] = str(scalar(x["is_correct"])).lower() in ("true", "1", "1.0")
            elif "result" in x:
                res[k] = x["result"] == "passed"
            else:
                res[k] = bool(scalar(x.get("passed", x.get("correct"))))
    return outs, res


data = {name: load(path) for name, path in RUNS.items()}
for name, (outs, res) in data.items():
    by = collections.Counter(k.split("/")[0] for k, v in res.items() if v)
    tot = collections.Counter(k.split("/")[0] for k in res)
    print(name, {b: f"{by[b]}/{tot[b]}" for b in tot}, "outputs", len(outs))
for a, b in itertools.combinations(data, 2):
    oa, ra = data[a]; ob, rb = data[b]
    for bench in ("sanitized_mbpp", "openai_humaneval"):
        ks = [k for k in ra if k.startswith(bench) and k in rb]
        if not ks:
            continue
        same = sum(oa[k]["output_ids"] == ob[k]["output_ids"] for k in ks)
        c = collections.Counter((ra[k], rb[k]) for k in ks)
        print(f"{a} vs {b} {bench}: identical {same}/{len(ks)}  pass->fail {c[True, False]}  fail->pass {c[False, True]}")

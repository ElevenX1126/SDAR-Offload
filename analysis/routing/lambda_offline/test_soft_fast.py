"""Compare the full route and selection sequence on recorded and tied inputs."""
import ast
import collections
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

torch.set_num_threads(1)
root = Path.home() / "sdar/runs/sdar-trace14-natural-20261204-025810/trace14"
weights = np.memmap(root / "steps.jsonl.logits.bin", dtype=np.float32, mode="c")
reqs = json.loads((root / "requests.json").read_text())["requests"]
include = {x["rid"] for x in reqs if x["item_id"] != "math_prm800k_500/168"}
src = Path("overlay/sglang/srt/layers/moe/paged_experts/executor.py").read_text()
fun = next(x for x in ast.parse(src).body if isinstance(x, ast.FunctionDef) and x.name == "greedy_swap")
source = ast.get_source_segment(src, fun)
source = source.replace("chosen=sorted(chosen)", "chosen=chosen")
namespace = dict(torch=torch, BLOCK=4, os=os, _LAST_DECISION={})
exec(source, namespace)
route = namespace["greedy_swap"]
notes = namespace["_LAST_DECISION"]
library = str(Path("libsdar_lambda_fast_soft.so").resolve())
btime, ftime = 0.0, 0.0
mismatches, events = 0, 0
os.environ.pop("SDAR_LAMBDA_FAST_LIBRARY", None)

def compare(ids, logits, pool):
    global btime, ftime, mismatches, events
    t = perf_counter()
    a, aw = route(ids, logits[:, :ids.shape[1]], logits, pool, "lam", lam=0.020,tail_beta=4.0,tail_trigger=.10)
    btime += perf_counter() - t
    choices = list(notes["chosen"])
    os.environ["SDAR_LAMBDA_FAST_LIBRARY"] = library
    t = perf_counter()
    b, bw = route(ids, logits[:, :ids.shape[1]], logits, pool, "lam", lam=0.020,tail_beta=4.0,tail_trigger=.10)
    ftime += perf_counter() - t
    os.environ.pop("SDAR_LAMBDA_FAST_LIBRARY")
    if choices != notes["chosen"] or not torch.equal(a,b) or not torch.equal(aw,bw):
        mismatches += 1
    events += 1

for t in (4, 8):
    l = torch.randn(t, 128, generator=torch.Generator().manual_seed(4+t))
    ids = l.topk(8, dim=-1).indices
    compare(ids, l, set(range(32)))
    compare(ids, torch.zeros_like(l), set(range(32)))
assert not mismatches

cnt = 0
cache = [collections.OrderedDict() for _ in range(48)]
prev = None
for line in (root / "steps.jsonl").open():
    batch = json.loads(line)
    if prev != batch["rid"]:
        cache = [collections.OrderedDict() for _ in range(48)]
        prev = batch["rid"]
    take = batch["phase"] == "decode" and prev in include
    for record in batch.get("routes", []):
        c = cache[record["layer_id"]]
        state = set(c)
        if take and len(state) >= 8:
            rows, experts = record["logits_shape"]
            if rows not in (4, 8):
                continue
            start = record["logits_offset"] // 4
            logits = torch.from_numpy(weights[start:start+rows*experts].reshape(rows,experts))
            ids = torch.tensor(record["topk_ids"], dtype=torch.int32)
            compare(ids, logits, state)
        needed = record["distinct"]
        order = [e for e in needed if e in c] + [e for e in needed if e not in c]
        for start in range(0, len(order), 32):
            wave = order[start:start+32]
            for e in wave:
                if e in c:
                    c.move_to_end(e)
            for e in wave:
                if e not in c:
                    if len(c) == 32:
                        c.popitem(last=False)
                    c[e] = None
    if take:
        cnt += 1
print(json.dumps(dict(events=events, mismatches=mismatches, decode_steps=cnt, baseline_us=1e6*btime/events,
                      fast_us=1e6*ftime/events)), flush=True)
assert mismatches == 0 and cnt == 628

"""Compare the GPU lambda prototype with the current CPU implementation."""

import ast
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from sglang.srt.layers.moe.paged_experts.gpu_lambda import gpu_lambda

run, trace = map(Path, sys.argv[1:])
source = run / "overlay/sglang/srt/layers/moe/paged_experts/executor.py"
tree = ast.parse(source.read_text())
tree.body = [node for node in tree.body if getattr(node, "name", "") in
             ("_distinct_cpu", "greedy_swap")]
import time

reference = dict(torch=torch, time=time, BLOCK=4, _SWAP_TIMING=False, _LAST_DECISION={})
exec(compile(tree, str(source), "exec"), reference)
data = np.memmap(trace / "steps.jsonl.logits.bin", mode="r", dtype=np.uint8)
stats = {4: Counter(), 8: Counter()}
mismatches = []
with torch.inference_mode(), (trace / "steps.jsonl").open() as records:
    for line in records:
        event = json.loads(line)
        if event["phase"] != "decode":
            continue
        for route in event["routes"]:
            shape = tuple(route.get("logits_shape", ()))
            if shape not in ((4, 128), (8, 128)) or stats[shape[0]]["checked"] >= 1200:
                continue
            count = stats[shape[0]]
            count["checked"] += 1
            logits = torch.from_numpy(np.ndarray(shape, dtype=np.float32, buffer=data,
                                                offset=route["logits_offset"]).copy())
            native = torch.tensor(route["topk_ids"], dtype=torch.int32)
            weights = torch.zeros_like(native, dtype=torch.float32)
            resident = {e for e, _ in route["resident_before"] if 0 <= e < 128}
            expected = reference["greedy_swap"](native, weights, logits, resident, "lam", lam=0.012)
            actual = gpu_lambda(native.cuda(), weights.cuda(), logits.cuda(), resident, 0.012)
            if actual is None:
                count["fallback"] += 1
                continue
            if (not torch.equal(actual[0].cpu(), expected[0]) or actual[2] != expected[2]
                    or not torch.allclose(actual[1].cpu(), expected[1], atol=1e-6, rtol=1e-5)):
                count["mismatch"] += 1
                if len(mismatches) < 4:
                    mismatches.append(dict(layer=route["layer_id"], rid=event["rid"], shape=shape,
                                           expected=expected[0].tolist(), actual=actual[0].tolist()))
            else:
                count["match"] += 1
        if all(row["checked"] == 1200 for row in stats.values()):
            break
print(json.dumps(dict(shapes=stats, mismatches=mismatches), indent=2), flush=True)
assert all(v["checked"] == 1200 and v["match"] > 0 and not v["mismatch"] for v in stats.values())

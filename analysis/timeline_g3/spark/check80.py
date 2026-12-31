"""Compare the two 80-item runs without printing generated text."""
import json
import sys
from collections import defaultdict
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(folder):
    meta = json.loads((folder / "requests.json").read_bytes())
    grouped = defaultdict(list)
    with (folder / "steps.jsonl").open() as src:
        for line in src:
            step = json.loads(line)
            grouped[step["rid"]].append(step)
    with (folder / "scheduler-audit.jsonl").open() as src:
        inputs = {item["rid"]: item["input_ids"] for item in map(json.loads, src)}
    reqs = meta["requests"]
    items = {q["item_id"]: (q, inputs[q["rid"]], grouped[q["rid"]]) for q in reqs}
    require(len(reqs) == len(items) == 80, "Expected 80 distinct questions")
    return meta, items


def check(run, reference, arm):
    require(arm in ("ar", "s2"), "Expected ar or s2")
    a, baseline = read(reference)
    b, test = read(run)
    require(list(test) == list(baseline), "Changed input order")
    for k in ("manifest_sha256", "sampling", "routing", "mode", "hit_first_mode", "cuda_graph_mode"):
        require(a[k] == b[k], "Changed " + k)
    require(b["mode"] == ("ar" if arm == "ar" else "b4"), "Wrong model")
    opt = b["options"]
    require(opt["dtype"] == "bfloat16" and opt["paged_experts_num_resident"] == 32, "BF16 / slots")
    require(b["hit_first_mode"] == "overlap" and b["cuda_graph_mode"] == "breakable", "Graph / overlap")
    fields = ("phase", "layers", "waves", "expert_loads", "expert_requests", "fused_pairs",
              "pager_read_bytes", "pager_read_calls", "hit_first_split_layers", "multiwave_layers")
    count = fw = cold = single = 0
    sec = 0.0
    for key, (req, inputs, rows) in test.items():
        old, x, ref = baseline[key]
        require(req["initial_residency"]["resident_pages"] == 0, f"{key} file cache")
        require(x == inputs and old["output_ids"] == req["output_ids"], f"{key} token change")
        require(len(ref) == len(rows) and any(s["phase"] == "decode" for s in rows), f"{key} steps")
        count += len(req["output_ids"])
        for i, (s, r) in enumerate(zip(rows, ref)):
            at = f"{key} step {i}"
            for field in fields:
                require(s[field] == r[field], f"{at} {field}")
            require(s["pager_buffered_reads"] == 0 and s["pager_read_bytes"] == 9437184*s["expert_loads"], at+" I/O")
            require(s["local_mode"] == 3 and s["local_hot"] == (s["hit_first_split_layers"] if s["phase"] == "decode" else 0), at+" local graph")
            if s["phase"] == "decode":
                require(s["local_built"] == (48 if arm == "ar" else 96), at+" graph capture")
                require(s["local_cold"] == s["hit_first_split_layers"], at+" mixed waves")
                require(s["local_cold"] + s["local_single"] + s["multiwave_layers"] == s["layers"] == 48, at+" layers")
                require(s["graph_replays"] == int(arm == "ar" or not s["fused_pairs"]), at+" outer graph")
                cold += s["local_cold"]
                single += s["local_single"]
                fw += 1
                sec += s["seconds"]
    require(min(cold, single, sec) > 0, "Missing G3 path or time")
    return dict(arm=arm, exact_questions=80, tokens=count, forwards=fw, hot=cold, cold=cold, single=single,
                decode_tps=count/sec, ms_per_forward=sec*1000/fw)


if __name__ == '__main__':
    print(json.dumps(check(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])))

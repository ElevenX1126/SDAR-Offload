"""Generate the assigned SDAR questions on one GPU with pinned expert backing."""

import hashlib
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from time import perf_counter


def audited_scheduler(*args, **kwargs):
    from sglang.srt.entrypoints.engine import run_scheduler_process
    from sglang.srt.layers.moe.paged_experts import method
    from sglang.srt.layers.moe.paged_experts.executor import EagerExecutor
    from sglang.srt.managers.scheduler import Scheduler
    from backing_store import PinnedExpertStore

    run = Path(os.environ["SDAR_RUN"])
    output = Path(os.environ["SDAR_OUTPUT"])
    manifest = json.loads((run / "manifest.json").read_text())
    items = {f"static-{i}": item for i, item in enumerate(manifest["items"])}
    params = manifest["sampling"]
    init_executor, run_batch = EagerExecutor.__init__, Scheduler.run_batch
    policies = []
    current = None

    def register(executor, *a, **k):
        init_executor(executor, *a, **k)
        policies.append((executor.policy, executor.num_experts))
        assert isinstance(executor.store, PinnedExpertStore)
        assert all(tensor.is_pinned() for tensor in executor.store.weights.values())

    def audit(scheduler, batch, *a, **k):
        nonlocal current
        (request,) = batch.reqs
        if request.rid != current:
            current = request.rid
            assert len(policies) == 48
            for policy, count in policies:
                assert policy.num_slots == 32 and count == 128
                policy.resident.clear()
                policy.resident.update((count + i, i) for i in range(policy.num_slots))
            if current in items:
                item = items[current]
                assert list(request.origin_input_ids) == item["input_ids"]
                sampling = request.sampling_params
                for key in ("max_new_tokens", "top_k", "top_p", "ignore_eos"):
                    assert getattr(sampling, key) == params[key], (current, key)
                assert sampling.temperature == 1 and sorted(sampling.stop_token_ids) == params["stop_token_ids"]
                dllm = scheduler.dllm_config
                assert dllm.block_size == 4 and dllm.sdar_block_prefill
                assert dllm.algorithm_config["threshold"] == 0.85
                assert dllm.algorithm_config["sdar_fused_commit"]
                with (output / "scheduler-audit.jsonl").open("a") as stream:
                    print(json.dumps({
                        "rid": current, "item_id": item["item_id"], "input_tokens": len(item["input_ids"]),
                        "block_size": dllm.block_size, "threshold": dllm.algorithm_config["threshold"],
                        "expert_slots": 32, "fused_commit": True,
                    }), file=stream)
        return run_batch(scheduler, batch, *a, **k)

    method.SSDExpertStore = PinnedExpertStore
    EagerExecutor.__init__ = register
    Scheduler.run_batch = audit
    return run_scheduler_process(*args, **kwargs)


def queued_items(path, worker):
    with closing(sqlite3.connect(f"file:{path}?mode=rw", uri=True, timeout=30)) as database:
        while True:
            with database:
                row = database.execute(
                    """UPDATE pending SET worker = ?
                       WHERE priority = (SELECT min(priority) FROM pending WHERE worker IS NULL)
                       RETURNING item_id""", (worker,),
                ).fetchone()
            if row is None:
                return
            yield row[0]


def main():
    run, model, queue = map(Path, sys.argv[1:4])
    gpu = int(sys.argv[4])
    output = run / f"gpu{gpu}"
    output.mkdir()
    os.environ.update(SDAR_RUN=str(run), SDAR_OUTPUT=str(output),
                      SGLANG_SSD_EXPERT_OFFLOAD="1")
    import sglang
    from run_case import stream_request
    from sglang.srt.entrypoints.engine import Engine

    raw = (run / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    frozen = json.loads((run / "frozen.json").read_text())
    assert hashlib.sha256(raw).hexdigest() == frozen["manifest_sha256"]
    assert sglang.__version__ == frozen["sglang"] and manifest["sampling"] == frozen["sampling"]
    options = dict(frozen["options"], model_path=str(model), tokenizer_path=str(model),
                   dllm_algorithm_config=str(run / "sdar-dllm.yaml"))
    mode = os.environ["SDAR_BOUNDARY_SWAP"]
    routing = {
        "mode": mode,
        "fused": mode == "lam",
        "ordinary_denoise": mode == "lam",
        "implementation": os.environ["SDAR_BOUNDARY_SWAP_IMPL"],
        "price": float(os.environ["SDAR_BOUNDARY_SWAP_LAMBDA"]),
        "price_t4": float(os.environ["SDAR_BOUNDARY_SWAP_LAMBDA_T4"]),
        "commit_exact": os.environ.get("SDAR_LAMBDA_COMMIT_EXACT") == "1",
        "commit_weight": float(os.environ.get("SDAR_LAMBDA_COMMIT_WEIGHT", "1.0")),
        "layer_lambda_scale": os.environ.get("SDAR_LAYER_LAMBDA_SCALE", ""),
        "weight_nsum": os.environ.get("SDAR_LAMBDA_WEIGHT_NSUM") == "1",
    }
    assert routing == frozen["routing"]
    assert options["paged_experts_num_resident"] == 32
    engine_params = manifest["sampling"]
    items = {item["item_id"]: (f"static-{i}", item) for i, item in enumerate(manifest["items"])}
    (output / "metadata.json").write_text(json.dumps({
        "options": options, "sampling": engine_params, "backend": "pinned",
        "gpu": os.environ["CUDA_VISIBLE_DEVICES"], "routing": routing,
    }, indent=2) + "\n")
    Engine.run_scheduler_process_func = staticmethod(audited_scheduler)
    engine = Engine(**options)
    try:
        with (output / "requests.jsonl").open("x") as stream:
            def generate(work):
                for item_id in work:
                    rid, item = items[item_id]
                    start = perf_counter()
                    reply, timing = stream_request(engine, item["input_ids"], engine_params, rid)
                    meta, ids = reply["meta_info"], reply["output_ids"]
                    finish = meta["finish_reason"]
                    assert meta["prompt_tokens"] == len(item["input_ids"])
                    assert meta["num_retractions"] == 0 and 0 < len(ids) <= engine_params["max_new_tokens"]
                    assert finish["type"] in ("stop", "length")
                    if finish["type"] == "stop":
                        assert finish["matched"] in engine_params["stop_token_ids"]
                    row = dict(rid=rid, item_id=item_id, input_tokens=meta["prompt_tokens"],
                               output_ids=ids, text=reply["text"], finish_reason=finish,
                               start=start, end=perf_counter(), **timing)
                    print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
                    os.fsync(stream.fileno())
                    print(f"{item_id} {len(ids)} output tokens {timing['wall_seconds']:.2f}s", flush=True)

            generate(queued_items(queue, gpu))
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()

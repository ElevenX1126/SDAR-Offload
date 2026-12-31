"""Run the fixed three prompts with a measured original or parallel SSD pager."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from run_case_impl import set_file_cache, stream_request


ITEM_IDS = ("IFEval/122", "gsm8k/181", "math_prm800k_500/74")


def snapshot(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def scheduler_process(*args, **kwargs):
    from sglang.srt.entrypoints.engine import run_scheduler_process
    from sglang.srt.managers.scheduler import Scheduler
    import pager_timing
    import bf16_uring_store
    from pager_timing import install
    stage_overlay = Path(os.environ["SDAR_BF16_PACK_ROOT"]).resolve().parent / "overlay"
    for mod in (pager_timing, bf16_uring_store):
        if not Path(mod.__file__).resolve().is_relative_to(stage_overlay):
            raise RuntimeError(f"Shadowed module: {mod.__file__}")

    install(int(os.environ["PAGER_READ_DEPTH"]))
    audit_path = Path(os.environ["PAGER_AUDIT_PATH"])
    original_run_batch = Scheduler.run_batch
    seen = set()

    def run_batch(scheduler, batch, *args, **kwargs):
        if len(batch.reqs) == 1:
            (request,) = batch.reqs
            if request.rid.startswith("measure-") and request.rid not in seen:
                params = request.sampling_params
                record = {
                    "rid": request.rid,
                    "input_ids": list(request.origin_input_ids),
                    "max_new_tokens": params.max_new_tokens,
                    "top_k": params.top_k,
                    "top_p": params.top_p,
                    "stop_token_ids": sorted(params.stop_token_ids or []),
                    "ignore_eos": params.ignore_eos,
                    "read_depth": int(os.environ["PAGER_READ_DEPTH"]),
                }
                if scheduler.dllm_config is not None:
                    record["block_size"] = scheduler.dllm_config.block_size
                    record["sdar_block_prefill"] = scheduler.dllm_config.sdar_block_prefill
                    record["algorithm_config"] = scheduler.dllm_config.algorithm_config
                with audit_path.open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
                seen.add(request.rid)
        return original_run_batch(scheduler, batch, *args, **kwargs)

    Scheduler.run_batch = run_batch
    return run_scheduler_process(*args, **kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("b4", "ar", "redhat-3"))
    parser.add_argument("depth", type=int, choices=(0, 4, 8))
    parser.add_argument("repeat", type=int)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir()
    trace = args.output.resolve() / "steps.jsonl"
    trace.touch(exist_ok=False)
    os.environ.update(
        SGLANG_SSD_EXPERT_OFFLOAD="1",
        SDAR_TRACE_ROUTES=os.environ.get("SDAR_TRACE_ROUTES", "0"),
        EXPERT_BENCH_STEPS=str(trace),
        PAGER_READ_DEPTH=str(args.depth),
        PAGER_AUDIT_PATH=str(args.output.resolve() / "scheduler-audit.jsonl"),
    )

    import sglang as sgl
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.layers.moe.paged_experts import executor, ssd_store

    fixture = json.loads(args.manifest.read_text())
    reference = json.loads(args.reference.read_text())
    items = {item["item_id"]: item for item in fixture["items"]}
    assert sgl.__version__ == reference["sglang"]
    assert fixture["sampling"] == reference["sampling"]
    options = reference["options"].copy()
    assert options["paged_experts_num_resident"] == 32
    assert ITEM_IDS and len(set(ITEM_IDS)) == len(ITEM_IDS)
    assert options["max_running_requests"] == 1
    assert options["disable_cuda_graph"] and options["dtype"] == "bfloat16"
    cg_mode = os.environ.get("SDAR_DECODE_CUDA_GRAPH", "disabled").strip().lower()
    if cg_mode == "breakable":
        options["disable_cuda_graph"] = False
        options["cuda_graph_config"] = {
            "decode": {"backend": "breakable", "bs": [1]},
            "prefill": {"backend": "disabled"},
        }
    elif cg_mode != "disabled":
        raise ValueError(f"Unsupported SDAR_DECODE_CUDA_GRAPH: {cg_mode}")
    if args.model == "b4":
        model = Path(options["model_path"]).with_name("SDAR-30B-A3B-Chat")
        config = args.output.resolve() / "sdar-dllm.yaml"
        config.write_text(
            f"threshold: {os.environ.get('SDAR_DLLM_THRESHOLD', '0.8')}\nsdar_block_prefill: true\n"
            "block_size: 4\nsdar_fused_commit: true\n"
        )
        options.update(
            model_path=str(model), tokenizer_path=str(model), trust_remote_code=True,
            dllm_algorithm="LowConfidence", dllm_algorithm_config=str(config),
        )
    elif args.model == "ar":
        options.update(
            speculative_algorithm=None, speculative_draft_model_path=None,
            speculative_num_steps=None, speculative_eagle_topk=None,
            speculative_num_draft_tokens=None,
        )
    else:
        assert options["speculative_algorithm"] == "EAGLE3"
        assert options["speculative_num_steps"] == 3

    if args.model not in ("ar", "b4"):
        raise ValueError("BF16 Stage-1 adapter supports only ar and b4")
    if (options["paged_experts_num_resident"] != 32
            or os.environ.get("SDAR_SSD_O_DIRECT") != "1"):
        raise ValueError("Expected 32 slots and O_DIRECT")
    stem = "SDAR-30B-A3B-Chat" if args.model == "b4" else "Qwen3-30B-A3B-Instruct-2507"
    model = Path("/path/to/models") / stem
    pack_dir = Path(os.environ["SDAR_BF16_PACK_ROOT"]).resolve() / stem
    pack_meta = json.loads((pack_dir / "manifest.json").read_text())
    if pack_meta["schema"] != "sdar-experts-bf16-contig-v1" or pack_meta["row_bytes"] != 9437184:
        raise ValueError("Wrong BF16 pack manifest")
    options.update(model_path=str(model), tokenizer_path=str(model))
    shards = [pack_dir / "experts.bin"]
    if shards[0].stat().st_size != 54 * 1024**3:
        raise ValueError("Invalid BF16 experts.bin size")
    result = {
        "mode": args.model,
        "bf16_stage1_storage": {
            "expert_file": str(shards[0]),
            "expert_bytes": pack_meta["row_bytes"],
            "sha256": pack_meta["packed_sha256"],
            "uring_depth": os.environ.get("SDAR_URING_DEPTH", str(args.depth)),
        },
        "hit_first_mode": os.environ["SDAR_HIT_FIRST_MODE"],
        "cuda_graph_mode": cg_mode,
        "routing": {
            key: os.environ.get(key)
            for key in (
                "SDAR_DLLM_THRESHOLD",
                "SDAR_BOUNDARY_SWAP",
                "SDAR_BOUNDARY_SWAP_LAMBDA",
                "SDAR_BOUNDARY_SWAP_LAMBDA_T4",
                "SDAR_BOUNDARY_SWAP_DENOISE",
                "SDAR_BOUNDARY_SWAP_IMPL",
                "SDAR_LAMBDA_COMMIT_WEIGHT",
                "SDAR_LAMBDA_COMMIT_EXACT",
                "SDAR_LAYER_LAMBDA_SCALE",
            )
        },
        "depth": args.depth,
        "repeat": args.repeat,
        "sglang": sgl.__version__,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "options": options,
        "sampling": fixture["sampling"],
        "source_files": {
            "executor": str(Path(executor.__file__).resolve()),
            "ssd_store": str(Path(ssd_store.__file__).resolve()),
        },
        "items": list(ITEM_IDS),
        "requests": [],
    }
    requests_path = args.output / "requests.json"
    snapshot(requests_path, result)
    Engine.run_scheduler_process_func = staticmethod(scheduler_process)
    engine = Engine(**options)
    try:
        engine.generate(
            input_ids=items[ITEM_IDS[0]]["input_ids"],
            sampling_params=fixture["sampling"], rid="warmup",
        )
        print("WARMUP_COMPLETE", flush=True)
        modes = os.environ.get("SDAR_PAIR_MODES","")
        schedule = []
        for q,item_id in enumerate(ITEM_IDS):
            if not modes:
                schedule.append((item_id,None))
            elif len(modes)==4 and len(set(modes))==4:
                # Williams design, balanced across position and predecessor.
                pattern=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))[q%4]
                schedule.extend((item_id,int(modes[i])) for i in pattern)
            else:
                schedule.extend((item_id,int(m)) for m in (modes if q%2==0 else modes[::-1]))
        for item_id,mode in schedule:
            item = items[item_id]
            state = set_file_cache(shards, "cold")
            rid = f"measure-cold-{item_id.replace('/', '-')}-{args.repeat}"
            if mode is not None:
                rid += f"-gmode{mode}"
            reply, times = stream_request(engine, item["input_ids"], fixture["sampling"], rid)
            assert reply["meta_info"]["prompt_tokens"] == len(item["input_ids"])
            result["requests"].append({
                "rid": rid, "item_id": item_id, "graph_mode":mode, "repeat": args.repeat,
                "initial_residency": state, "input_tokens": len(item["input_ids"]),
                "output_ids": reply["output_ids"], "text": reply["text"],
                "finish_reason": reply["meta_info"]["finish_reason"], **times,
            })
            snapshot(requests_path, result)
            print(
                f"ITEM_COMPLETE {item_id} depth={args.depth} repeat={args.repeat} "
                f"wall={times['wall_seconds']:.3f} tokens={len(reply['output_ids'])}",
                flush=True,
            )
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()

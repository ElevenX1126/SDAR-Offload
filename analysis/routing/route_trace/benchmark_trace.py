"""Collect detailed clean-path b4 expert routes for three representative prompts."""

import argparse
import json
import os
from pathlib import Path

from run_case_impl import set_file_cache, stream_request


ITEM_IDS = ("IFEval/122", "gsm8k/181", "math_prm800k_500/74")


def snapshot(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def model_shards(model):
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    return sorted({(model / name).resolve() for name in index.values()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=("fused", "unfused"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("ar_reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    args.output.mkdir()
    trace = (args.output / "steps.jsonl").resolve()
    trace.touch(exist_ok=False)
    os.environ.update(
        SGLANG_SSD_EXPERT_OFFLOAD="1",
        SDAR_TRACE_ROUTES="1",
        EXPERT_BENCH_STEPS=str(trace),
    )

    import sglang as sgl
    from sglang.srt.entrypoints.engine import Engine

    fixture = json.loads(args.manifest.read_text())
    items = {item["item_id"]: item for item in fixture["items"]}
    for item_id in ITEM_IDS:
        assert item_id in items, item_id
    sampling = fixture["sampling"]
    reference = json.loads(args.ar_reference.read_text())
    assert sgl.__version__ == reference["sglang"]
    options = reference["options"].copy()
    assert options["paged_experts_num_resident"] == 64
    qwen = Path(options["model_path"])
    sdar = qwen.with_name("SDAR-30B-A3B-Chat")
    fused = args.variant == "fused"
    config = args.output.resolve() / "sdar-dllm.yaml"
    config.write_text(
        "threshold: 0.8\n"
        "sdar_block_prefill: true\n"
        "block_size: 4\n"
        f"sdar_fused_commit: {str(fused).lower()}\n"
    )
    options.update(
        model_path=str(sdar),
        tokenizer_path=str(sdar),
        trust_remote_code=True,
        dllm_algorithm="LowConfidence",
        dllm_algorithm_config=str(config),
    )
    shards = model_shards(sdar)
    result = {
        "mode": f"sdar-b4-0.80-{args.variant}-route-trace",
        "sglang": sgl.__version__,
        "options": options,
        "sampling": sampling,
        "items": list(ITEM_IDS),
        "requests": [],
    }
    requests_path = args.output / "requests.json"
    snapshot(requests_path, result)

    engine = Engine(**options)
    try:
        engine.generate(
            input_ids=items[ITEM_IDS[0]]["input_ids"],
            sampling_params=sampling,
            rid="warmup",
        )
        print("warmup complete", flush=True)
        for item_id in ITEM_IDS:
            item = items[item_id]
            state = set_file_cache(shards, "cold")
            rid = f"measure-cold-{item_id.replace('/', '-')}-1"
            reply, times = stream_request(
                engine, item["input_ids"], sampling, rid
            )
            meta = reply["meta_info"]
            result["requests"].append(
                {
                    "rid": rid,
                    "item_id": item_id,
                    "repeat": 1,
                    "initial_residency": state,
                    "input_tokens": meta["prompt_tokens"],
                    "output_ids": reply["output_ids"],
                    "text": reply["text"],
                    "finish_reason": meta["finish_reason"],
                    **times,
                }
            )
            snapshot(requests_path, result)
            print(
                f"{item_id} wall={times['wall_seconds']:.1f}s "
                f"out={len(reply['output_ids'])}",
                flush=True,
            )
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()

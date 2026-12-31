"""Run one model and capacity with cold and warm Linux file caches."""

import argparse
import ctypes
import json
import mmap
import os
import re
from pathlib import Path
from time import perf_counter

from validate import PROMPTS, eagle3_options, midlength_case, prompt_ids, save


LIBC = ctypes.CDLL(None, use_errno=True)
LIBC.mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
LIBC.mincore.restype = ctypes.c_int
PAGE_SIZE = mmap.PAGESIZE
RESIDENCY_MASK = bytes(value & 1 for value in range(256))


def page_residency(shard, size):
    pages = (size + PAGE_SIZE - 1) // PAGE_SIZE
    vector = (ctypes.c_ubyte * pages)()
    with mmap.mmap(shard.fileno(), size, access=mmap.ACCESS_COPY) as mapping:
        cell = ctypes.c_char.from_buffer(mapping)
        error = LIBC.mincore(ctypes.addressof(cell), size, vector)
        del cell
        if error:
            errno = ctypes.get_errno()
            raise OSError(errno, os.strerror(errno), shard.name)
    return bytes(vector).translate(RESIDENCY_MASK)


def residency(paths):
    resident = total = 0
    for path in paths:
        with path.open("rb") as shard:
            pages = page_residency(shard, os.fstat(shard.fileno()).st_size)
        resident += pages.count(b"\x01")
        total += len(pages)
    return {"resident_pages": resident, "total_pages": total, "fraction": resident / total}


def set_file_cache(shards, mode):
    if mode == "cold":
        for path in shards:
            with path.open("rb") as shard:
                os.posix_fadvise(shard.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        state = residency(shards)
        if state["fraction"] > 0.01:
            raise RuntimeError(f"Cold file cache exceeds 1% page residency: {state}")
        return state
    state = residency(shards)
    buffer = memoryview(bytearray(8 * 1024 * 1024))
    for _ in range(5):
        if state["fraction"] >= 0.99:
            return state
        for path in shards:
            with path.open("rb", buffering=0) as shard:
                size = os.fstat(shard.fileno()).st_size
                for missing in re.finditer(b"\x00+", page_residency(shard, size)):
                    offset = missing.start() * PAGE_SIZE
                    end = min(missing.end() * PAGE_SIZE, size)
                    while offset < end:
                        count = min(end - offset, len(buffer))
                        read = os.preadv(shard.fileno(), [buffer[:count]], offset)
                        if not read:
                            raise OSError(f"Short read while warming {path}")
                        offset += read
        state = residency(shards)
    if state["fraction"] >= 0.99:
        return state
    raise RuntimeError(f"Warm file cache is below 99% page residency: {state}")


def stream_request(engine, ids, sampling, rid):
    started = perf_counter()
    first_seconds = None
    first_tokens = 0
    response = None
    for response in engine.generate(input_ids=ids, sampling_params=sampling, rid=rid, stream=True):
        if first_seconds is None and response["output_ids"]:
            first_seconds = perf_counter() - started
            first_tokens = len(response["output_ids"])
    if first_seconds is None or response is None:
        raise RuntimeError(f"No streamed output for {rid}")
    return response, {
        "wall_seconds": perf_counter() - started,
        "ttft_seconds": first_seconds,
        "first_chunk_tokens": first_tokens,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("qwen3", "sdar"))
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("slots", type=int, choices=(8, 24, 32))
    parser.add_argument("output", type=Path)
    parser.add_argument("--warm-first", action="store_true")
    parser.add_argument("--sdar-block-prefill", action="store_true")
    parser.add_argument("--eagle-workload", action="store_true")
    parser.add_argument("--eagle3-draft", type=Path)
    parser.add_argument("--eagle3-steps", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    if args.sdar_block_prefill and args.model != "sdar":
        parser.error("--sdar-block-prefill requires SDAR")
    if args.eagle_workload and args.model != "qwen3":
        parser.error("--eagle-workload requires Qwen3")
    if args.eagle3_draft and not args.eagle_workload:
        parser.error("--eagle3-draft requires --eagle-workload")

    args.output.mkdir(parents=True, exist_ok=True)
    steps = (args.output / "steps.jsonl").resolve()
    steps.touch(exist_ok=False)
    os.environ["EXPERT_BENCH_STEPS"] = str(steps)
    os.environ["SGLANG_SSD_EXPERT_OFFLOAD"] = "1"

    import sglang as sgl
    from transformers import AutoTokenizer

    sdar = args.model == "sdar"
    directory = args.model_dir.resolve()
    model = str(directory)
    weights = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted({(directory / name).resolve() for name in weights.values()})
    options = dict(
        model_path=model, tokenizer_path=model, trust_remote_code=sdar,
        tp_size=1, dtype="bfloat16", context_length=2048, max_total_tokens=4096,
        max_running_requests=1, mem_fraction_static=0.72, attention_backend="flashinfer",
        moe_runner_backend="triton", disable_cuda_graph=True, disable_radix_cache=True,
        enable_paged_experts=True, paged_experts_num_resident=args.slots,
        weight_loader_disable_mmap=True,
        model_loader_extra_config=json.dumps({"enable_multithread_load": False}),
    )
    if sdar:
        config = (args.output / "sdar-dllm.yaml").resolve()
        settings = "threshold: 0.9\n"
        if args.sdar_block_prefill:
            settings += "sdar_block_prefill: true\n"
        config.write_text(settings)
        options.update(dllm_algorithm="LowConfidence", dllm_algorithm_config=str(config))
        if args.sdar_block_prefill:
            options["log_level"] = "info"
    if args.eagle_workload:
        options.update(disable_overlap_schedule=True, incremental_streaming_output=False)
    if args.eagle3_draft:
        options.update(eagle3_options(args.eagle3_draft, args.eagle3_steps))
    generation = {"temperature": 0, "max_new_tokens": 32}
    conditions = ["warm", "cold"] if args.warm_first else ["cold", "warm"]
    result = {
        "model": args.model, "slots": args.slots, "options": options, "sglang": sgl.__version__,
        "generation": generation, "conditions": conditions, "requests": [],
        "sdar_block_prefill": args.sdar_block_prefill,
        "decoding": "eagle3" if args.eagle3_draft else "ar",
    }
    output = args.output / "requests.json"
    save(output, result)
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=sdar)
    cases = [("short", prompt_ids(tokenizer, prompt), generation) for prompt in PROMPTS]
    if args.eagle_workload:
        _, ids, sampling = midlength_case(tokenizer)
        cases.append(("128-in-128-out", ids, sampling))
    engine = sgl.Engine(**options)
    try:
        print("Warming inference kernels", flush=True)
        _, warmup_ids, warmup_sampling = cases[1]
        engine.generate(input_ids=warmup_ids, sampling_params=warmup_sampling, rid="warmup")
        for mode in conditions:
            for index, (workload, ids, sampling) in enumerate(cases):
                state = set_file_cache(shards, mode)
                print(f"Starting {mode} prompt {index + 1}, resident={state['fraction']:.4%}", flush=True)
                rid = f"measure-{args.model}-{args.slots}-{mode}-{index + 1}"
                if args.eagle_workload:
                    reply, times = stream_request(engine, ids, sampling, rid)
                else:
                    start = perf_counter()
                    reply = engine.generate(input_ids=ids, sampling_params=sampling, rid=rid)
                    times = {"wall_seconds": perf_counter() - start}
                assert reply["meta_info"]["prompt_tokens"] == len(ids) and reply["output_ids"]
                if workload == "128-in-128-out":
                    assert len(ids) == len(reply["output_ids"]) == 128
                result["requests"].append({
                    "rid": rid, "file_cache": mode, "initial_residency": state, "workload": workload,
                    "input_ids": ids, "output_ids": reply["output_ids"],
                    "finish_reason": reply["meta_info"]["finish_reason"],
                    "speculation": {k: v for k, v in reply["meta_info"].items() if k.startswith("spec_")},
                    **times,
                })
                save(output, result)
                print(f"Completed {mode} prompt {index + 1} in {times['wall_seconds']:.2f}s", flush=True)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()

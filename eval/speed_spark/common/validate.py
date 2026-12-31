"""Compare resident and SSD-paged SGLang decoding on fixed greedy prompts."""

import argparse
import json
import os
import time
from itertools import zip_longest
from pathlib import Path


PROMPTS = (
    "What is 2 + 3? Answer with only the number.",
    "Explain in two short sentences why the sky appears blue.",
    "Write a short Python function named add that returns the sum of two numbers.",
)


def eagle3_options(draft, steps=3):
    return dict(
        speculative_algorithm="EAGLE3", speculative_draft_model_path=str(draft.resolve()),
        speculative_num_steps=steps, speculative_eagle_topk=1,
        speculative_num_draft_tokens=steps + 1,
        disable_overlap_schedule=True,
    )


def prompt_ids(tokenizer, prompt):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
    )
    return tokenizer.encode(text, add_special_tokens=False)


def midlength_case(tokenizer):
    marker = "FIXED_CONTEXT_PLACEHOLDER"
    prompt = (
        "Explain caching and streaming to a new engineer in a few paragraphs. "
        "Use the following context as background. " + marker
    )
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
    )
    prefix, suffix = text.split(marker)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    context = (
        "A cache retains recently used data so future requests can avoid slower storage. "
        "When capacity is limited, a replacement policy decides which data to keep. "
        "Streaming processes input in order and can make results available incrementally. "
    ) * 8
    count = 128 - len(prefix_ids) - len(suffix_ids)
    context_ids = tokenizer.encode(context, add_special_tokens=False)
    assert 0 < count <= len(context_ids)
    return ("Caching and streaming (128 input tokens)", prefix_ids + context_ids[:count] + suffix_ids,
            {"temperature": 0, "max_new_tokens": 128, "ignore_eos": True})


def compare(reference, result):
    if reference["options"] != result["options"] or reference["generation"] != result["generation"]:
        raise ValueError("Resident and SSD runs must use the same model and generation settings")
    if reference["expert_mode"] != "resident" or result["expert_mode"] != "ssd":
        raise ValueError("Comparison expects a resident reference and SSD result")
    expected = reference.get("expected_requests", len(PROMPTS))
    if len(reference["requests"]) != expected or len(result["requests"]) != expected:
        raise ValueError("Comparison requires a response to every prompt")
    comparisons = []
    for old, new in zip(reference["requests"], result["requests"]):
        if old["input_ids"] != new["input_ids"]:
            raise ValueError("Tokenized inputs differ")
        if old.get("sampling") != new.get("sampling"):
            raise ValueError("Per-request generation settings differ")
        old_ids = old["output_ids"]
        new_ids = new["output_ids"]
        first_difference = next(
            ({"position": i, "resident_id": a, "ssd_id": b}
             for i, (a, b) in enumerate(zip_longest(old_ids, new_ids)) if a != b),
            None,
        )
        comparisons.append({
            "prompt": new["prompt"], "resident_tokens": len(old_ids), "ssd_tokens": len(new_ids),
            "first_difference": first_difference,
        })
        if result["options"].get("speculative_algorithm"):
            for name, response in (("resident", old), ("ssd", new)):
                comparisons[-1][f"{name}_speculation"] = {
                    key: value for key, value in response["meta_info"].items()
                    if key.startswith("spec_")
                }
    return {"matched": all(case["first_difference"] is None for case in comparisons), "cases": comparisons}


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("qwen3", "sdar"))
    parser.add_argument("mode", choices=("resident", "ssd"))
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--slots-per-layer", type=int, default=8)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--attention", default="flashinfer")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--sdar-block-prefill", action="store_true")
    parser.add_argument("--eagle3-draft", type=Path)
    parser.add_argument("--eagle3-steps", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--extended-qwen3", action="store_true")
    args = parser.parse_args()
    if args.sdar_block_prefill and args.model != "sdar":
        parser.error("--sdar-block-prefill requires SDAR")
    extended = args.extended_qwen3 or args.eagle3_draft is not None
    if extended and args.model != "qwen3":
        parser.error("Extended speculative-decoding comparisons require Qwen3")

    if args.mode == "ssd":
        os.environ["SGLANG_SSD_EXPERT_OFFLOAD"] = "1"
    else:
        os.environ.pop("SGLANG_SSD_EXPERT_OFFLOAD", None)

    import sglang as sgl
    from transformers import AutoTokenizer

    sdar = args.model == "sdar"
    model = str(args.model_dir.resolve())
    options = dict(
        model_path=model, tokenizer_path=model, trust_remote_code=sdar,
        tp_size=1, dtype="bfloat16", context_length=2048, max_total_tokens=4096,
        max_running_requests=1, mem_fraction_static=0.72, attention_backend=args.attention,
        moe_runner_backend="triton", disable_cuda_graph=True, disable_radix_cache=True,
        enable_deterministic_inference=args.deterministic, weight_loader_disable_mmap=True,
        model_loader_extra_config=json.dumps({"enable_multithread_load": False}),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if sdar:
        config = args.output.parent.resolve() / "sdar-dllm.yaml"
        settings = "threshold: 0.9\n"
        if args.sdar_block_prefill:
            settings += "sdar_block_prefill: true\n"
        config.write_text(settings)
        options.update(dllm_algorithm="LowConfidence", dllm_algorithm_config=str(config))
    generation = {"temperature": 0, "max_new_tokens": 32}
    if extended:
        options["disable_overlap_schedule"] = True
    if args.eagle3_draft:
        options.update(eagle3_options(args.eagle3_draft, args.eagle3_steps))
    report = {"options": options, "expert_mode": args.mode, "generation": generation, "requests": []}
    if args.mode == "ssd":
        report["slots_per_layer"] = args.slots_per_layer
    if args.sdar_block_prefill:
        report["sdar_block_prefill"] = True
    engine_options = dict(options)
    if args.sdar_block_prefill or extended:
        engine_options["log_level"] = "info"
    if args.mode == "ssd":
        engine_options.update(enable_paged_experts=True, paged_experts_num_resident=args.slots_per_layer)
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=sdar)
    cases = [(prompt, prompt_ids(tokenizer, prompt), generation) for prompt in PROMPTS]
    if extended:
        cases.extend((
            ("Single-token output limit", cases[0][1], {**generation, "max_new_tokens": 1}),
            midlength_case(tokenizer),
        ))
        report["expected_requests"] = len(cases)
    save(args.output, report)
    engine = sgl.Engine(**engine_options)
    try:
        for prompt, input_ids, sampling in cases:
            started = time.monotonic()
            response = engine.generate(input_ids=input_ids, sampling_params=sampling)
            if not response["output_ids"]:
                raise RuntimeError(f"Empty token output for {prompt!r}")
            if response["meta_info"]["prompt_tokens"] != len(input_ids):
                raise RuntimeError(f"Engine tokenized or resized the supplied input for {prompt!r}")
            response.update(prompt=prompt, input_ids=input_ids, seconds=time.monotonic() - started)
            if extended:
                response["sampling"] = sampling
                if (sampling.get("ignore_eos") or sampling["max_new_tokens"] == 1) and (
                    len(response["output_ids"]) != sampling["max_new_tokens"]
                ):
                    raise RuntimeError(f"Unexpected length for {prompt!r}")
            report["requests"].append(response)
            save(args.output, report)
    finally:
        engine.shutdown()

    if args.reference:
        comparison = compare(json.loads(args.reference.read_text()), report)
        save(args.output.with_suffix(".comparison.json"), comparison)
        print(json.dumps(comparison, ensure_ascii=False), flush=True)
        if not comparison["matched"]:
            raise SystemExit(2)
    print(f"Completed {args.model} {args.mode}", flush=True)


if __name__ == "__main__":
    main()

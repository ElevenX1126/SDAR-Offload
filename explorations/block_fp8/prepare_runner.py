"""Generate a separate benchmark entry point. This script never starts SGLang."""
import argparse
from pathlib import Path
from install import one

# Apply after the original AR / SDAR options have been built. Preserve every other setting.
SELECT = '''    if args.model not in ("ar", "b4"):
        raise ValueError("This FP8 adapter supports only Qwen3 AR and SDAR B4")
    if (args.depth != 4 or options["paged_experts_num_resident"] != 32
            or os.environ.get("SDAR_HIT_FIRST_MODE") != "baseline"
            or os.environ.get("SDAR_SSD_O_DIRECT") != "1"):
        raise ValueError("Expected 32 slots, depth 4, O_DIRECT and the synchronous baseline")
    original = Path(options["model_path"])
    stem = "SDAR-30B-A3B-Chat" if args.model == "b4" else "Qwen3-30B-A3B-Instruct-2507"
    model_name = stem + "-Experts-FP8-B128"
    pack_dir = Path(os.environ["SDAR_FP8_PACK_ROOT"]).resolve() / model_name
    pack_meta = json.loads((pack_dir / "manifest.json").read_text())
    model = Path(pack_meta["model"])
    if model.name != model_name or pack_meta["row_bytes"] != 4718592:
        raise ValueError("Wrong FP8 pack for this benchmark arm")
    if pack_meta["schema"] != "sdar-experts-fp8-b128-v1":
        raise ValueError("Unsupported FP8 pack version")
    options.update(model_path=str(model), tokenizer_path=str(model))
    # The HF shards only supply the non-experts at startup. Cold-cache checks
    # must target the file actually used by the SSD pager during generation.
    shards = [pack_dir / "experts.bin"]
    if shards[0].stat().st_size != 27 * 1024**3:
        raise ValueError("Invalid expert file size")
'''


def adapt(source):
    before = '''    model = Path(options["model_path"])
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted({model / name for name in index.values()})
'''
    src = one(source, before, SELECT)
    # Fail early if an older import path shadows the Phase 2 modules.
    src = one(src, "    from pager_timing import install", '''    import pager_timing
    import parallel_store
    from pager_timing import install
    from sglang.srt.layers.moe.paged_experts import fp8_layout
    overlay = Path(os.environ["SDAR_FP8_PACK_ROOT"]).resolve().parent / "overlay"
    for module in (pager_timing, parallel_store, fp8_layout):
        if not Path(module.__file__).resolve().is_relative_to(overlay):
            raise RuntimeError(f"Wrong Phase 2 module: {module.__file__}")''')
    return one(src, '        "mode": args.model,', '''        "mode": args.model,
        "fp8_storage": {
            "original_model": str(original), "expert_file": str(shards[0]),
            "expert_bytes": pack_meta["row_bytes"], "sha256": pack_meta["packed_sha256"],
            "scales_sha256": pack_meta["scales_sha256"],
        },''')


def generate(experiment, target):
    changed = adapt((experiment/"benchmark.py").read_text())
    run_fixed = (experiment/"run_fixed.py").read_text()
    compile(changed, "benchmark.py", "exec")
    compile(run_fixed, "run_fixed.py", "exec")
    target.mkdir(exist_ok=False)
    (target/"benchmark.py").write_text(changed)
    (target/"run_fixed.py").write_text(run_fixed)


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("experiment",type=Path)
    cli.add_argument("target",type=Path)
    a=cli.parse_args()
    generate(a.experiment,a.target)

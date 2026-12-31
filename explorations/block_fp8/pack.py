"""Pack validated Phase 1 checkpoints, without mutating them or their shards."""
import argparse
import hashlib
import json
import os
import shutil
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from fp8_layout import (CONFIG, FP8, INDEX, PROJECTIONS, SCALES, SCHEMA, WEIGHTS,
                        Layout, file_stamp, require, sha)

MODELS = ("Qwen3-30B-A3B-Instruct-2507", "SDAR-30B-A3B-Chat")
DEFAULT = Path(__file__).resolve().parent


def build(model, root, conversion):
    start = time.monotonic()
    model = model.resolve()
    root.mkdir(exist_ok=True, parents=True)
    dest = root / model.name
    temp = root / ("." + model.name + ".partial")
    require(not dest.exists() and not temp.exists(), f"Refusing to overwrite {dest} or {temp}")
    require(conversion["status"] == "verified" and Path(conversion["destination"]).resolve() == model,
            "Phase 1 manifest mismatch")
    spec = Layout.read(model)
    require(shutil.disk_usage(root).free > spec.size + 2*spec.size//4096 + 1048576, "Insufficient space")
    index = json.loads((model / INDEX).read_text())["weight_map"]
    files = sorted(set(index.values()))
    require(all(Path(name).name == name and name.endswith(".safetensors") for name in files),
            "Bad shard name")
    stamps = {f: file_stamp(model/f) for f in files}
    source_hash = {}
    for name in [CONFIG, INDEX, *files]:
        actual = sha(model/name)
        require(actual == conversion["output_sha256"][name], f"Phase 1 digest mismatch: {name}")
        source_hash[name] = actual
    print("SOURCE_VERIFIED", model.name, len(files), flush=True)
    temp.mkdir()
    tables = {n: torch.empty(shape, dtype=torch.float32) for n, shape in spec.scales().items()}
    stream_hash = hashlib.sha256()
    count = 0
    with ExitStack() as opened, (temp / WEIGHTS).open("xb") as stream:
        shards = {name: opened.enter_context(safe_open(model / name, framework="pt", device="cpu"))
                  for name in files}

        def read(key):
            return shards[index[key]].get_tensor(key)

        for layer in range(spec.layers):
            for expert in range(spec.experts):
                require(stream.tell() == spec.offset(layer, expert), "Bad row offset")
                for p in PROJECTIONS:
                    key = f"model.layers.{layer}.mlp.experts.{expert}.{p}_proj.weight"
                    w, s = read(key), read(key+"_scale_inv")
                    n, h = spec.intermediate, spec.hidden
                    shape = (h, n) if p == "down" else (n, h)
                    require(w.dtype == FP8 and tuple(w.shape) == shape and w.is_contiguous(), key)
                    require(s.dtype == torch.float32 and tuple(s.shape) == tuple(k//128 for k in shape),
                            key + "_scale_inv")
                    if p == "down":
                        target = tables["w2_weight_scale_inv"][layer, expert]
                    else:
                        target = tables["w13_weight_scale_inv"][layer, expert].chunk(2)[p == "up"]
                    target.copy_(s)
                    data = memoryview(w.view(torch.uint8).numpy()).cast("B")
                    require(stream.write(data) == len(data), "Short write")
                    stream_hash.update(data)
                    count += 1
            if (layer+1) % 8 == 0 or layer+1 == spec.layers:
                print(model.name, "layers", layer+1, "of", spec.layers, flush=True)
        stream.flush()
        os.fsync(stream.fileno())
    binary = temp / WEIGHTS
    require(binary.stat().st_size == spec.size and sha(binary) == stream_hash.hexdigest(),
            "Packed file readback failed")
    require(sum(".experts." in k for k in index) == 2*count, "Unexpected expert tensors")
    for t in tables.values():
        require(bool(torch.isfinite(t).all()) and bool((t > 0).all()), "Invalid scales")
    save_file(tables, temp/SCALES)
    with safe_open(temp/SCALES, framework="pt", device="cpu") as f:
        for name, ref in tables.items():
            require(torch.equal(f.get_tensor(name), ref), f"Scale readback mismatch {name}")
    require(stamps == {f: file_stamp(model/f) for f in files}, "Source changed while packing")
    info = dict(schema=SCHEMA, model=str(model), layout=vars(spec), order=list(PROJECTIONS),
                row_bytes=spec.row, projections=count, bytes=spec.size,
                scale_bytes=sum(t.nbytes for t in tables.values()), packed_stamp=file_stamp(binary),
                packed_sha256=stream_hash.hexdigest(), scales_sha256=sha(temp/SCALES),
                source_sha256=source_hash, source_stamps=stamps, seconds=time.monotonic()-start)
    (temp/"manifest.json").write_text(json.dumps(info, indent=2, sort_keys=True)+"\n")
    require(not dest.exists(), "Destination already exists")
    temp.rename(dest)
    print("PACK_VERIFIED", dest, info["packed_sha256"], round(info["seconds"], 2), flush=True)
    return info


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--phase1", type=Path, default=DEFAULT.parent / "phase1-fp8-20261229")
    cli.add_argument("--root", type=Path, default=DEFAULT / "packs")
    cli.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = cli.parse_args()
    for name in args.models:
        record = json.loads((args.phase1/(name+".conversion.json")).read_text())
        model = Path(record["destination"])
        require(Layout.read(model) == Layout(48, 128, 2048, 768), "Unexpected model geometry")
        build(model, args.root, record)
    print("ALL_PACKS_VERIFIED")

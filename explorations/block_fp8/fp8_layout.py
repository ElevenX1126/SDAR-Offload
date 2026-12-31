"""Shared read-only metadata for packed E4M3FN experts. No SGLang dependency."""
import hashlib
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from safetensors.torch import load_file

SCHEMA = "sdar-experts-fp8-b128-v1"
INDEX = "model.safetensors.index.json"
WEIGHTS = "experts.bin"
SCALES = "scales.safetensors"
CONFIG = "config.json"
PROJECTIONS = ("gate", "up", "down")
FP8 = torch.float8_e4m3fn


def sha(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


@dataclass(frozen=True)
class Layout:
    layers: int
    experts: int
    hidden: int
    intermediate: int

    @classmethod
    def read(cls, model):
        config = json.loads((model / CONFIG).read_text())
        q = config["quantization_config"]
        require(q.get("quant_method") == "fp8" and q.get("weight_block_size") == [128, 128]
                and q.get("fmt") == "e4m3" and q.get("activation_scheme") == "dynamic",
                "Expected dynamic 128x128 block E4M3")
        spec = cls(*(config[k] for k in ("num_hidden_layers", "num_experts", "hidden_size",
                                         "moe_intermediate_size")))
        require(min(vars(spec).values()) > 0 and not (spec.hidden % 128 or spec.intermediate % 128),
                "Invalid expert geometry")
        return spec

    @property
    def row(self):
        return self.hidden * self.intermediate * 3

    @property
    def size(self):
        return self.row * self.layers * self.experts

    def offset(self, layer, expert):
        return (layer * self.experts + expert) * self.row

    def shapes(self):
        h, n = self.hidden, self.intermediate
        return {"w13_weight": (2*n, h), "w2_weight": (h, n),
                "w13_weight_scale_inv": (2*n//128, h//128),
                "w2_weight_scale_inv": (h//128, n//128)}

    def scales(self):
        return {name: (self.layers, self.experts, *shape)
                for name, shape in self.shapes().items() if name.endswith("_scale_inv")}


def validate_slots(layer, slots, names, spec):
    shapes = spec.shapes()
    require(set(names) == shapes.keys(), f"Unexpected FP8 parameters: {names}")
    for name, shape in shapes.items():
        tensor = getattr(layer, name)
        dtype = torch.float32 if name.endswith("_scale_inv") else FP8
        require(tensor.dtype == dtype and tuple(tensor.shape) == (slots, *shape)
                and tensor.device == layer.w13_weight.device and tensor.is_contiguous(),
                f"Unsupported FP8 slot layout: {name} {tensor.dtype} {tuple(tensor.shape)}")


@lru_cache(maxsize=2)
def load_pack(model, directory, device):
    """Read the small scale table once. Never stream all payloads at startup."""
    m = json.loads((directory / "manifest.json").read_text())
    spec = Layout.read(model)
    require(m["schema"] == SCHEMA and m["layout"] == vars(spec)
            and m["order"] == list(PROJECTIONS) and m["row_bytes"] == spec.row
            and m["model"] == str(model), "FP8 pack does not belong to this model")
    for name in [INDEX, CONFIG]:
        require(sha(model/name) == m["source_sha256"][name], f"Changed {name}")
    files = set(json.loads((model / INDEX).read_text())["weight_map"].values())
    require(files == m["source_stamps"].keys(), "Incomplete FP8 source file list")
    for name in files:
        require(file_stamp(model/name) == m["source_stamps"][name], f"Stale FP8 pack: {name}")
    binary = directory / WEIGHTS
    require(binary.stat().st_size == spec.size and file_stamp(binary) == m["packed_stamp"],
            "Truncated or stale packed weights")
    require(sha(directory / SCALES) == m["scales_sha256"], "Wrong FP8 scale table")
    tables = load_file(directory / SCALES, device="cpu")
    require(tables.keys() == spec.scales().keys(), "Missing scale table")
    for name, shape in spec.scales().items():
        tensor = tables[name]
        require(tensor.dtype == torch.float32 and tuple(tensor.shape) == shape
                and bool(torch.isfinite(tensor).all()) and bool((tensor > 0).all()),
                f"Invalid {name}")
    return spec, binary, {name: value.to(device) for name, value in tables.items()}


class PackedRows:
    def __init__(self, model_dir, layer, experts, slots):
        model = Path(model_dir).resolve()
        root = os.environ.get("SDAR_FP8_PACK_ROOT")
        require(root, "Set SDAR_FP8_PACK_ROOT to the directory containing both packs")
        spec, self.path, tables = load_pack(model, Path(root).resolve()/model.name,
                                            layer.w13_weight.device)
        self.layer = layer.layer_id
        require(0 <= self.layer < spec.layers and experts == spec.experts, "Wrong layer or expert count")
        validate_slots(layer, slots, spec.shapes(), spec)
        self.scales = {name: tensor[self.layer] for name, tensor in tables.items()}
        self.spec, self.slots = spec, slots
        self.locations = tuple((self.path, spec.offset(self.layer, e), spec.row, None)
                               for e in range(experts))

    def entries(self, loads):
        for expert, slot in loads:
            require(0 <= slot < self.slots and 0 <= expert < self.spec.experts, "Invalid expert or slot")
            yield slot, expert, self.locations[expert]

    @torch.no_grad()
    def fill(self, layer, entry, view):
        slot, expert, _ = entry
        spec = self.spec
        require(len(view) == spec.row and self.layer == layer.layer_id, "Bad expert buffer or layer")
        # Keep the caller's mmap alive until both blocking H2D copies complete.
        raw = torch.frombuffer(view, dtype=torch.uint8).view(FP8)
        split = spec.row * 2 // 3
        layer.w13_weight[slot].copy_(raw[:split].view(2*spec.intermediate, spec.hidden))
        layer.w2_weight[slot].copy_(raw[split:].view(spec.hidden, spec.intermediate))
        # Same CUDA stream as the subsequent GEMM. Both use the original, global id.
        for name, table in self.scales.items():
            getattr(layer, name)[slot].copy_(table[expert])

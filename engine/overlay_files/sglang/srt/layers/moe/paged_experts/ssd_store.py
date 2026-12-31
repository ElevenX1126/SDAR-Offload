"""Safetensors-backed expert storage for SGLang's eager pager."""

import json
import logging
import os
import re
import struct
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open

from sglang.srt.layers.moe.paged_experts import dio


logger = logging.getLogger(__name__)
EXPERT_TENSOR = re.compile(
    r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight"
)


def enabled():
    return os.environ.get("SGLANG_SSD_EXPERT_OFFLOAD") == "1"


def resident_weights(shards):
    """Read only non-expert payloads during model startup."""
    omitted = 0
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as source:
            for name in sorted(source.keys()):
                if EXPERT_TENSOR.fullmatch(name):
                    omitted += 1
                    continue
                # Stage this tensor in ordinary RAM before the CUDA weight loader.
                yield name, source.get_tensor(name).clone()
    if not omitted:
        raise ValueError("SSD expert paging requires individual expert tensors in the checkpoint")
    logger.info("SSD expert paging skipped %d expert tensor payloads at startup", omitted)


@lru_cache(maxsize=1)
def expert_index(model_dir):
    """Index payload locations while reading only the safetensors headers."""
    directory = Path(model_dir)
    weight_map = json.loads((directory / "model.safetensors.index.json").read_text())["weight_map"]
    found = {}
    for filename in sorted(set(weight_map.values())):
        path = directory / filename
        with path.open("rb") as shard:
            (header_size,) = struct.unpack("<Q", shard.read(8))
            header = json.loads(shard.read(header_size))
        offsets = []
        end = 0
        for name, tensor in header.items():
            match = EXPERT_TENSOR.fullmatch(name)
            if match is None:
                continue
            if weight_map.get(name) != filename or tensor["dtype"] != "BF16":
                raise ValueError(f"Unsupported SSD expert tensor {name} in {filename}")
            start, stop = tensor["data_offsets"]
            layer_id, expert_id, projection = match.groups()
            offset = 8 + header_size + start
            offsets.append(offset)
            end = max(end, offset + stop - start)
            found[(int(layer_id), int(expert_id), projection)] = (
                path, offset, stop - start, tuple(tensor["shape"])
            )
        dio.note_shard(path, offsets, end)
    return found


class SSDExpertStore:
    """Fill SGLang's caller-provided slots, one BF16 projection at a time."""

    PROJECTIONS = (("gate", "w13_weight", "w1"), ("up", "w13_weight", "w3"), ("down", "w2_weight", "w2"))

    def __init__(self, model_dir, layer, num_experts, slots):
        index = expert_index(model_dir)
        self.rows = tuple(
            tuple(index[layer.layer_id, expert, projection] for projection, _, _ in self.PROJECTIONS)
            for expert in range(num_experts)
        )
        self.layer_id = layer.layer_id
        self.slots = slots
        self.loads = 0
        self.bytes_read = 0
        logger.info("SSD expert paging allocated layer=%d slots=%d", self.layer_id, self.slots)

    def page_in(self, layer, loads):
        for expert, slot in loads:
            for (_, parameter_name, shard_id), location in zip(self.PROJECTIONS, self.rows[expert]):
                path, offset, size, shape = location
                view = dio.read(path, offset, size)
                if view is not None:
                    weight = torch.frombuffer(view, dtype=torch.bfloat16).reshape(shape)
                else:
                    with path.open("rb") as shard:
                        raw = bytearray(os.pread(shard.fileno(), size, offset))
                    if len(raw) != size:
                        raise OSError(f"Short read for layer {self.layer_id}, expert {expert}: {path}")
                    weight = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(shape)
                layer._weight_loader_impl(
                    param=getattr(layer, parameter_name), loaded_weight=weight,
                    weight_name=parameter_name, shard_id=shard_id, expert_id=slot,
                )
                self.bytes_read += size
                del weight
            self.loads += 1
        if loads and self.loads == len(loads):
            logger.info(
                "SSD expert paging first wave layer=%d experts=%d application_bytes=%d",
                self.layer_id, self.loads, self.bytes_read,
            )

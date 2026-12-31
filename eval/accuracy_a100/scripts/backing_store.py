"""Refill the existing expert slots from a prepacked CPU or CUDA backing store."""

import logging
import os
from contextlib import ExitStack

import torch
from sglang.srt.layers.moe.paged_experts.ssd_store import SSDExpertStore


logger = logging.getLogger(__name__)


class BackedExpertStore(SSDExpertStore):
    backing_device = "cuda:1"

    def __init__(self, model_dir, layer, num_experts, slots):
        super().__init__(model_dir, layer, num_experts, slots)
        compute = torch.device("cuda:0")
        backing = torch.device(self.backing_device)
        pin = backing.type == "cpu"
        if not pin and not (
            torch.cuda.can_device_access_peer(compute, backing)
            and torch.cuda.can_device_access_peer(backing, compute)
        ):
            raise RuntimeError("This trial requires bidirectional CUDA peer access")

        self.weights = {}
        for name in ("w13_weight", "w2_weight"):
            target = getattr(layer, name)
            assert target.device == compute and target.is_contiguous()
            packed = torch.empty(
                (num_experts, *target.shape[1:]), dtype=target.dtype, device=backing, pin_memory=pin,
            )
            packed.is_transposed = getattr(target, "is_transposed", False)
            self.weights[name] = packed
        self.expert_bytes = sum(weight[0].nbytes for weight in self.weights.values())

        largest = max(location[2] for row in self.rows for location in row)
        staging = torch.empty(largest, dtype=torch.uint8, device="cpu", pin_memory=True)
        buffer = memoryview(staging.numpy())
        paths = {location[0] for row in self.rows for location in row}
        with ExitStack() as stack:
            shards = {path: stack.enter_context(path.open("rb")) for path in paths}
            for expert, row in enumerate(self.rows):
                for (_, name, shard_id), (path, offset, size, shape) in zip(self.PROJECTIONS, row):
                    received = os.preadv(shards[path].fileno(), [buffer[:size]], offset)
                    if received != size:
                        raise OSError(f"Short read for layer {self.layer_id}, expert {expert}: {path}")
                    # Use the existing loader to pack gate/up and down in the fused runner's layout.
                    layer._weight_loader_impl(
                        param=self.weights[name],
                        loaded_weight=staging[:size].view(torch.bfloat16).reshape(shape),
                        weight_name=name,
                        shard_id=shard_id,
                        expert_id=expert,
                    )
        logger.info(
            "Expert backing layer=%d device=%s bytes=%d pinned=%s",
            self.layer_id, backing, self.expert_bytes * num_experts,
            all(weight.is_pinned() for weight in self.weights.values()),
        )

    def page_in(self, layer, loads):
        if not loads:
            return
        w13 = layer.w13_weight.data
        w2 = layer.w2_weight.data
        source_w13 = self.weights["w13_weight"]
        source_w2 = self.weights["w2_weight"]
        for expert, slot in loads:
            # The copies are ordered before the eager wave reads the slots.
            w13[slot].copy_(source_w13[expert], non_blocking=True)
            w2[slot].copy_(source_w2[expert], non_blocking=True)
        self.loads += len(loads)
        self.bytes_read += self.expert_bytes * len(loads)


class PinnedExpertStore(BackedExpertStore):
    backing_device = "cpu"

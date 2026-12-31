"""Read the existing SSD pager's missing projections with bounded concurrency."""

import atexit
import mmap
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from functools import lru_cache

import torch
from sglang.srt.layers.moe.paged_experts import dio
from sglang.srt.layers.moe.paged_experts.ssd_store import SSDExpertStore


def read_projection(fd, destination, offset):
    while destination:
        read = os.preadv(fd, [destination], offset)
        if read == 0:
            raise OSError(f"Short SSD expert read at byte {offset}")
        offset += read
        destination = destination[read:]


class ProjectionReader:
    def __init__(self, depth):
        self.depth = depth
        self.files = {}
        self.buffers = []
        self.capacity = 0
        self.executor = ThreadPoolExecutor(max_workers=depth, thread_name_prefix="expert-read")

    def _submit(self, entry, buffer):
        path, offset, size, _ = entry[-1]
        span = dio.window(path, offset, size)
        if span is not None:
            start, length, residue = span
            fd = dio.fd(path)
        else:
            residue = 0
            start = offset
            length = size
            if path not in self.files:
                self.files[path] = path.open("rb")
            fd = self.files[path].fileno()
        destination = memoryview(buffer)[:length]
        future = self.executor.submit(read_projection, fd, destination, start)
        return future, entry, buffer, destination, residue, size

    def load(self, projections, largest, fill):
        # One scheduler thread calls this method. Allocate once for its largest projection.
        if largest > self.capacity:
            if dio.enabled():
                self.buffers = [mmap.mmap(-1, largest + dio.BLOCK) for _ in range(self.depth)]
            else:
                self.buffers = [bytearray(largest) for _ in range(self.depth)]
            self.capacity = largest
        pending = deque()
        try:
            for buffer, entry in zip(self.buffers, projections):
                pending.append(self._submit(entry, buffer))
            while pending:
                future, entry, buffer, destination, residue, size = pending[0]
                future.result()
                fill(entry, destination[residue : residue + size])
                pending.popleft()
                following = next(projections, None)
                if following is not None:
                    pending.append(self._submit(following, buffer))
        finally:
            if pending:
                for future, *_ in pending:
                    future.cancel()
                wait([future for future, *_ in pending])

    def close(self):
        self.executor.shutdown(wait=True)
        for file in self.files.values():
            file.close()


@lru_cache(maxsize=1)
def reader():
    shared = ProjectionReader(depth=int(os.environ["SGLANG_EXPERT_READ_DEPTH"]))
    atexit.register(shared.close)
    return shared


class ParallelExpertStore(SSDExpertStore):
    def __init__(self, model_dir, layer, num_experts, slots):
        super().__init__(model_dir, layer, num_experts, slots)
        self.reader = reader()
        self.largest_projection = max(location[2] for row in self.rows for location in row)

    def page_in(self, layer, loads):
        if not loads:
            return
        projections = (
            (slot, parameter, shard, location)
            for expert, slot in loads
            for (_, parameter, shard), location in zip(self.PROJECTIONS, self.rows[expert], strict=True)
        )

        def fill(entry, destination):
            slot, parameter, shard, (_, _, size, shape) = entry
            weight = torch.frombuffer(destination, dtype=torch.bfloat16).reshape(shape)
            # The existing BF16 eager loader copies synchronously before reuse of the input buffer.
            layer._weight_loader_impl(
                param=getattr(layer, parameter), loaded_weight=weight,
                weight_name=parameter, shard_id=shard, expert_id=slot,
            )
            self.bytes_read += size

        self.reader.load(projections, self.largest_projection, fill)
        self.loads += len(loads)

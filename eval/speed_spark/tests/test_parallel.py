"""Validate the depth-4 parallel read path against buffered reads."""

import random
from pathlib import Path

from sglang.srt.layers.moe.paged_experts import dio, ssd_store
from parallel_store import ProjectionReader


def main(model):
    model = Path(model).expanduser()
    index = ssd_store.expert_index(model)
    keys = random.Random(1).sample(sorted(index), 8)
    reader = ProjectionReader(4)
    got = {}

    def fill(entry, destination):
        got[entry[0]] = destination.tobytes()

    entries = iter(
        (slot, "parameter", "shard", index[key]) for slot, key in enumerate(keys)
    )
    largest = max(index[key][2] for key in keys)
    reader.load(entries, largest, fill)
    reader.close()
    for slot, key in enumerate(keys):
        path, offset, size, _ = index[key]
        with path.open("rb") as shard:
            shard.seek(offset)
            expected = shard.read(size)
        assert got[slot] == expected, key
    print(f"parallel matched {len(keys)}/{len(keys)} fallbacks={dio._fallbacks[0]}")


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else "~/models/SDAR-30B-A3B-Chat")

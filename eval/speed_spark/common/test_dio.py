"""Read expert tensors through dio and compare with buffered pread."""

import random
import sys
from pathlib import Path

from sglang.srt.layers.moe.paged_experts import dio, ssd_store


def main(model):
    model = Path(model).expanduser()
    index = ssd_store.expert_index(model)
    shards = sorted({entry[0] for entry in index.values()})
    direct = sum(dio.use_direct(path) for path in shards)
    print(f"model={model.name} shards={len(shards)} registered={direct}")
    rng = random.Random(0)
    keys = rng.sample(sorted(index), min(24, len(index)))
    checked = 0
    for key in keys:
        path, offset, size, _ = index[key]
        view = dio.read(path, offset, size)
        if view is None:
            print("fallback", key, offset % 4096)
            continue
        with path.open("rb") as shard:
            shard.seek(offset)
            expected = shard.read(size)
        assert view.tobytes() == expected, key
        checked += 1
    print(f"matched {checked}/{len(keys)}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "~/models/SDAR-30B-A3B-Chat")

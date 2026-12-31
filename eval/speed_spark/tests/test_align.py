"""Exercise the padded-window and EOF-tail paths of dio.read."""

import os
import tempfile
from pathlib import Path

from sglang.srt.layers.moe.paged_experts import dio


def payload(path, offset, size):
    with open(path, "rb") as source:
        source.seek(offset)
        return source.read(size)


def main():
    rng = os.urandom
    body = rng(9 * 4096 + 1000)
    handle, name = tempfile.mkstemp(prefix="dio-align-")
    os.write(handle, body)
    os.close(handle)
    path = Path(name)
    try:
        dio.note_shard(path, [1234], path.stat().st_size)
        cases = [
            (1234, 5000),                      # fully inside
            (4096 * 3 + 17, 4096 * 2),         # unaligned start
            (path.stat().st_size - 3000, 2500),  # ends before EOF
            (path.stat().st_size - 1500, 1500),  # ends exactly at EOF
            (path.stat().st_size - 700, 700),    # short tail only
        ]
        for offset, size in cases:
            view = dio.read(path, offset, size)
            assert view is not None, (offset, size)
            assert view.tobytes() == body[offset : offset + size], (offset, size)
        print(f"align cases ok fallbacks={dio._fallbacks[0]}")
    finally:
        path.unlink()


if __name__ == "__main__":
    main()

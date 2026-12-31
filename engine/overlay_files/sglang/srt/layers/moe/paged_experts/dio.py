"""O_DIRECT expert reads: aligned windows, no page-cache traffic.

Enabled with SDAR_SSD_O_DIRECT=1.  Every expert projection is read straight from
the SSD into a 4KB-aligned anonymous mmap, then handed to the existing loader.
The 4KB residue is computed per tensor, because a Qwen3-style shard holds several
layers and its expert tensors do not share one residue.

A tensor whose padded window would run past EOF is read as an aligned prefix
plus a <4KB buffered tail; if even that is impossible the read returns None and
the caller falls back to the buffered path (counted and reported at exit).
"""

import atexit
import mmap
import os
import threading
from time import perf_counter

BLOCK = 4096

_known = set()
_fds = {}
_local = threading.local()
_metrics_lock = threading.Lock()
_reported = set()
_fallbacks = [0]
_registered = [False]


def enabled():
    return os.environ.get("SDAR_SSD_O_DIRECT") == "1"


def note_shard(path, offsets, end):
    """Register a shard as O_DIRECT-capable."""
    _known.add(str(path))
    install_report()


def use_direct(path):
    return enabled() and str(path) in _known


def fd(path):
    key = str(path)
    handle = _fds.get(key)
    if handle is None:
        handle = _fds[key] = os.open(key, os.O_RDONLY | os.O_DIRECT)
        atexit.register(os.close, handle)
        if key not in _reported:
            _reported.add(key)
            print(f"O_DIRECT open {key}", flush=True)
    return handle


def _buffer(size):
    buffers = getattr(_local, "buffers", None)
    if buffers is None:
        buffers = _local.buffers = {}
    buffer = buffers.get(size)
    if buffer is None:
        buffer = buffers[size] = mmap.mmap(-1, size)
    return buffer


def _record(elapsed, size):
    try:
        from . import ssd_benchmark
    except Exception:
        return
    metrics = ssd_benchmark._batch_metrics
    if metrics is None:
        return
    with _metrics_lock:
        metrics.pager_read_service_seconds = getattr(
            metrics, "pager_read_service_seconds", 0.0
        ) + elapsed
        metrics.pager_read_calls = getattr(metrics, "pager_read_calls", 0) + 1
        metrics.pager_read_bytes = getattr(metrics, "pager_read_bytes", 0) + size


def shape(offset, size):
    """Return (start, length, residue) for the padded read window."""
    residue = offset % BLOCK
    start = offset - residue
    length = (residue + size + BLOCK - 1) // BLOCK * BLOCK
    return start, length, residue


def window(path, offset, size):
    """Return an aligned window that stays inside the file, or None."""
    if not use_direct(path):
        return None
    start, length, residue = shape(offset, size)
    if start + length > os.fstat(fd(path)).st_size:
        _fallbacks[0] += 1
        return None
    return start, length, residue


def _read_tail(path, offset, count):
    with open(path, "rb", buffering=0) as source:
        source.seek(offset)
        data = source.read(count)
    if len(data) != count:
        raise OSError(f"Short buffered tail read {path} at {offset}: {len(data)} != {count}")
    return data


def read(path, offset, size):
    """Return an aligned memoryview for [offset, offset+size), or None."""
    if not use_direct(path):
        return None
    start, length, residue = shape(offset, size)
    need = residue + size
    file = fd(path)
    end = os.fstat(file).st_size
    aligned = length if start + length <= end else (end - start) // BLOCK * BLOCK
    if aligned >= need:
        tail = 0
    else:
        tail = need - aligned
        if tail > BLOCK:
            _fallbacks[0] += 1
            return None
    buffer = _buffer((need + BLOCK - 1) // BLOCK * BLOCK)
    destination = memoryview(buffer)[:aligned]
    if aligned:
        started = perf_counter()
        got = os.preadv(file, [destination], start)
        _record(perf_counter() - started, min(size, aligned))
        if got < aligned:
            raise OSError(
                f"Short O_DIRECT read {path} start={start} got={got} need={aligned}"
            )
    if tail:
        buffer[aligned:need] = _read_tail(path, start + aligned, tail)
    return destination[residue:need] if aligned >= need else memoryview(buffer)[residue:need]


def report():
    if enabled():
        print(
            f"O_DIRECT summary registered_shards={len(_known)} fallbacks={_fallbacks[0]}",
            flush=True,
        )


def install_report():
    if not _registered[0]:
        _registered[0] = True
        atexit.register(report)

"""Contiguous BF16 expert paging with Linux io_uring (SQPOLL + OP_READ_FIXED + adaptive splits) + 4KiB Pinned async copy stream."""
from __future__ import annotations

import atexit
import ctypes
import hashlib
import json
import logging
import os
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import torch

from sglang.srt.layers.moe.paged_experts import dio, ssd_benchmark
from sglang.srt.layers.moe.paged_experts.ssd_store import SSDExpertStore

logger = logging.getLogger(__name__)

SCHEMA = "sdar-experts-bf16-contig-v1"
LAYERS = 48
EXPERTS = 128
HIDDEN = 2048
INTERMEDIATE = 768
PROJ_BYTES = INTERMEDIATE * HIDDEN * 2  # 3,145,728 B
W13_BYTES = PROJ_BYTES * 2              # 6,291,456 B
W2_BYTES = PROJ_BYTES                   # 3,145,728 B
ROW_BYTES = PROJ_BYTES * 3              # 9,437,184 B = 9.00 MiB = 2304 * 4096
TOTAL_BYTES = LAYERS * EXPERTS * ROW_BYTES


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _stamp(path: Path) -> list[int]:
    st = path.stat()
    return [st.st_size, st.st_mtime_ns]


@lru_cache(maxsize=2)
def load_bf16_pack(model_dir_str: str, pack_root_str: str) -> Path:
    model = Path(model_dir_str).resolve()
    pack_dir = Path(pack_root_str).resolve() / model.name
    manifest_path = pack_dir / "manifest.json"
    m = json.loads(manifest_path.read_text())
    if m.get("schema") != SCHEMA or m.get("row_bytes") != ROW_BYTES or m.get("total_bytes") != TOTAL_BYTES:
        raise ValueError(f"Invalid BF16 pack schema/size in {manifest_path}")
    if m.get("model") != str(model):
        raise ValueError(f"BF16 pack model mismatch: {m.get('model')} != {model}")
    for fname in ("config.json", "model.safetensors.index.json"):
        if _sha256(model / fname) != m["source_sha256"][fname]:
            raise ValueError(f"Source {fname} changed since BF16 pack build")
    binary = pack_dir / "experts.bin"
    if binary.stat().st_size != TOTAL_BYTES or _stamp(binary) != m["packed_stamp"]:
        raise ValueError(f"Truncated or stale BF16 experts.bin: {binary}")
    return binary


class _UringLib:
    def __init__(self, so_path: Path):
        lib = ctypes.CDLL(str(so_path))
        lib.uring_create_ex.argtypes = [ctypes.c_uint, ctypes.c_int]
        lib.uring_create_ex.restype = ctypes.c_void_p
        lib.uring_destroy.argtypes = [ctypes.c_void_p]
        lib.uring_register_buffers.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.c_int,
        ]
        lib.uring_register_buffers.restype = ctypes.c_int
        lib.uring_register_files.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
        ]
        lib.uring_register_files.restype = ctypes.c_int
        lib.uring_prep_read_fixed.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint32,
            ctypes.c_uint64, ctypes.c_uint16, ctypes.c_int, ctypes.c_uint64,
        ]
        lib.uring_prep_read_fixed.restype = ctypes.c_int
        lib.uring_submit.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        lib.uring_submit.restype = ctypes.c_int
        lib.uring_wait_batch.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int,
        ]
        lib.uring_wait_batch.restype = ctypes.c_int
        self.lib = lib


@dataclass
class UringReadBatch:
    """In-flight io_uring batch; supports staged submit -> wait_and_fill for Hit-First overlap."""
    engine: "UringPinnedEngine"
    file_arg: int
    fixed_file: int
    layer_id: int
    splits: int
    pending_loads: deque  # remaining (expert, slot) not yet submitted to SQ
    inflight_exp: dict    # buf_idx -> [expert, slot, remaining_chunks]
    inflight_sqes: int    # total in-flight chunk CQEs

    @property
    def pending(self) -> bool:
        return bool(self.inflight_sqes > 0 or self.pending_loads)

    def cancel(self):
        self.engine.cancel(self)


class UringPinnedEngine:
    """Process-wide io_uring (SQPOLL + OP_READ_FIXED) + 4KiB CUDA Pinned ring + async copy stream."""

    def __init__(self, depth: int, device: torch.device):
        so_path = Path(__file__).resolve().parent / "_uring_reader_v3.so"
        if not so_path.is_file():
            raise FileNotFoundError(f"Missing compiled _uring_reader_v3.so at {so_path}")
        self.lib = _UringLib(so_path).lib
        self.depth = int(os.environ.get("SDAR_URING_DEPTH", str(depth)))
        self.sqpoll_ms = int(os.environ.get("SDAR_URING_SQPOLL_MS", "0"))
        self.split_mode = os.environ.get("SDAR_URING_SPLIT_MODE", "adaptive")  # adaptive | 1 | 2 | 4

        # Try 48 pinned buffers first; fall back smoothly if RLIMIT_MEMLOCK caps IORING_REGISTER_BUFFERS.
        requested_pool = int(os.environ.get("SDAR_URING_POOL", str(max(self.depth * 12, 48))))
        self.device = device
        self.copy_stream = torch.cuda.Stream(device=device)

        self.ring = None
        self.pool_size = 0
        self._raw_storage = []
        self.buf_ptrs: list[int] = []
        self.buf_w13: list[torch.Tensor] = []
        self.buf_w2: list[torch.Tensor] = []
        self.buf_events: list[torch.cuda.Event] = []
        self.buf_busy: list[bool] = []
        self.free_bufs: deque[int] = deque()

        for cand_pool in (requested_pool, 32, 16):
            if cand_pool > requested_pool:
                continue
            ring = self.lib.uring_create_ex(256, self.sqpoll_ms)
            if not ring and self.sqpoll_ms > 0:
                logger.warning("SQPOLL unavailable; falling back to standard io_uring")
                ring = self.lib.uring_create_ex(256, 0)
            if not ring:
                raise OSError("io_uring_setup failed")

            raws, ptrs, w13s, w2s = [], [], [], []
            for _ in range(cand_pool):
                raw = torch.empty(ROW_BYTES + 4096, dtype=torch.uint8, device="cpu", pin_memory=True)
                pad = (-raw.data_ptr()) % 4096
                aligned = raw[pad : pad + ROW_BYTES]
                if aligned.data_ptr() % 4096 != 0:
                    raise RuntimeError("Pinned buffer not 4KiB aligned")
                raws.append(raw)
                ptrs.append(aligned.data_ptr())
                w13s.append(aligned[:W13_BYTES].view(torch.bfloat16).view(2 * INTERMEDIATE, HIDDEN))
                w2s.append(aligned[W13_BYTES:].view(torch.bfloat16).view(HIDDEN, INTERMEDIATE))

            c_addrs = (ctypes.c_uint64 * cand_pool)(*ptrs)
            c_lens = (ctypes.c_uint64 * cand_pool)(*([ROW_BYTES] * cand_pool))
            rc = self.lib.uring_register_buffers(ring, c_addrs, c_lens, cand_pool)
            if rc == 0:
                self.ring = ring
                self.pool_size = cand_pool
                self._raw_storage = raws
                self.buf_ptrs = ptrs
                self.buf_w13 = w13s
                self.buf_w2 = w2s
                self.buf_events = [torch.cuda.Event() for _ in range(cand_pool)]
                self.buf_busy = [False] * cand_pool
                self.free_bufs = deque(range(cand_pool))
                logger.info("io_uring initialized: sqpoll_ms=%d pool=%d fixed_buffers=True depth=%d split=%s",
                            self.sqpoll_ms, self.pool_size, self.depth, self.split_mode)
                break
            self.lib.uring_destroy(ring)
            del raws, ptrs, w13s, w2s
            logger.warning("IORING_REGISTER_BUFFERS failed for pool=%d (rc=%d), retrying smaller", cand_pool, rc)

        if self.ring is None:
            raise OSError("Failed to register fixed buffers with io_uring")

        self._tags = (ctypes.c_uint64 * 64)()
        self._res = (ctypes.c_int32 * 64)()
        self._fds: dict[Path, tuple[int, int, int]] = {}  # path -> (os_fd, file_arg, is_fixed_file)

    def open_direct(self, path: Path) -> tuple[int, int]:
        if path in self._fds:
            _, file_arg, is_fixed = self._fds[path]
            return file_arg, is_fixed
        flags = os.O_RDONLY | (os.O_DIRECT if dio.enabled() else 0)
        fd = os.open(str(path), flags)
        if not self._fds:
            c_fds = (ctypes.c_int * 1)(fd)
            rc = self.lib.uring_register_files(self.ring, c_fds, 1)
            if rc == 0:
                self._fds[path] = (fd, 0, 1)
                return 0, 1
        self._fds[path] = (fd, fd, 0)
        return fd, 0

    def _choose_splits(self, n_loads: int) -> int:
        if self.split_mode == "1":
            return 1
        if self.split_mode == "2":
            return 2
        if self.split_mode == "4":
            return 4
        # Adaptive: 4x2.25MiB for 1-2 missing experts (maximizes NVMe QD), 2x4.50MiB for >=3
        return 4 if n_loads <= 2 else 2

    def _acquire_buf(self) -> int:
        b = self.free_bufs.popleft()
        if self.buf_busy[b]:
            if not self.buf_events[b].query():
                self.buf_events[b].synchronize()
            self.buf_busy[b] = False
        return b

    def _prep_expert_sqes(self, file_arg: int, fixed_file: int, base_layer_off: int,
                          expert: int, b: int, splits: int) -> int:
        chunk = ROW_BYTES // splits
        off = base_layer_off + expert * ROW_BYTES
        ptr = self.buf_ptrs[b]
        for s in range(splits):
            co = s * chunk
            # Encode buf_idx in low 16 bits, expected chunk size in high bits for verification
            tag = (chunk << 16) | b
            self.lib.uring_prep_read_fixed(
                self.ring, file_arg, ptr + co, chunk, off + co, b, fixed_file, tag
            )
        return splits

    def submit(self, file_arg: int, fixed_file: int, layer_id: int, loads, *, queue_all: bool = False) -> UringReadBatch:
        metrics = ssd_benchmark._batch_metrics
        t0 = perf_counter() if metrics is not None else 0.0

        # Ensure copy_stream waits for prior GPU kernels on default stream BEFORE overwriting any evicted slot.
        self.copy_stream.wait_stream(torch.cuda.current_stream(self.device))

        pending = deque(loads)
        n_total = len(pending)
        splits = self._choose_splits(n_total)
        inflight_exp: dict[int, list[int]] = {}
        limit = min(n_total, self.pool_size if queue_all else self.depth)
        submitted_sqes = 0
        base_layer_off = layer_id * EXPERTS * ROW_BYTES
        for _ in range(limit):
            expert, slot = pending.popleft()
            b = self._acquire_buf()
            submitted_sqes += self._prep_expert_sqes(file_arg, fixed_file, base_layer_off, expert, b, splits)
            inflight_exp[b] = [expert, slot, splits]
        if submitted_sqes > 0:
            if ssd_benchmark.tl_live:
                ssd_benchmark.mark(f"ISSUE|{submitted_sqes}")
            ret = self.lib.uring_submit(self.ring, submitted_sqes)
            if ssd_benchmark.tl_live:
                ssd_benchmark.mark("SUBMITTED")
            if ret < 0:
                raise OSError(f"io_uring_submit failed: {ret}")

        if metrics is not None:
            metrics.pager_submit_seconds += perf_counter() - t0
        return UringReadBatch(
            engine=self, file_arg=file_arg, fixed_file=fixed_file, layer_id=layer_id,
            splits=splits, pending_loads=pending, inflight_exp=inflight_exp, inflight_sqes=submitted_sqes,
        )

    @torch.no_grad()
    def wait_and_fill(self, layer, batch: UringReadBatch) -> tuple[int, int]:
        metrics = ssd_benchmark._batch_metrics
        completed_loads = 0
        completed_bytes = 0
        base_layer_off = batch.layer_id * EXPERTS * ROW_BYTES
        w13 = layer.w13_weight
        w2 = layer.w2_weight
        splits = batch.splits

        while batch.inflight_sqes > 0:
            tw0 = perf_counter() if metrics is not None else 0.0
            got = self.lib.uring_wait_batch(self.ring, self._tags, self._res, 64, 1)
            if got <= 0:
                raise OSError(f"io_uring_wait_batch failed: {got}")
            if metrics is not None:
                metrics.pager_read_wait_seconds += perf_counter() - tw0

            if ssd_benchmark.tl_live:
                ssd_benchmark.mark(f"CQE|{got}")
            batch.inflight_sqes -= got
            ready_experts = []
            got_bytes = 0
            for k in range(got):
                tag = int(self._tags[k])
                b = tag & 0xFFFF
                expected_sz = tag >> 16
                n = int(self._res[k])
                if n != expected_sz:
                    raise OSError(f"Short O_DIRECT io_uring read: {n} != {expected_sz}")
                got_bytes += n
                st = batch.inflight_exp[b]
                st[2] -= 1
                if st[2] == 0:
                    expert, slot, _ = batch.inflight_exp.pop(b)
                    ready_experts.append((b, expert, slot))

            if metrics is not None:
                metrics.pager_read_calls += got
                metrics.pager_read_bytes += got_bytes

            if ready_experts:
                tf0 = perf_counter() if metrics is not None else 0.0
                with torch.cuda.stream(self.copy_stream):
                    for b, expert, slot in ready_experts:
                        w13[slot].copy_(self.buf_w13[b], non_blocking=True)
                        w2[slot].copy_(self.buf_w2[b], non_blocking=True)
                        self.buf_events[b].record(self.copy_stream)
                        self.buf_busy[b] = True
                        completed_loads += 1
                        completed_bytes += ROW_BYTES
                if metrics is not None:
                    metrics.pager_slot_fill_host_seconds += perf_counter() - tf0
                    metrics.pager_slot_fill_calls += len(ready_experts)

                for b, _, _ in ready_experts:
                    self.free_bufs.append(b)

                if batch.pending_loads:
                    ts0 = perf_counter() if metrics is not None else 0.0
                    to_sub = 0
                    while batch.pending_loads and len(batch.inflight_exp) < self.depth and self.free_bufs:
                        expert, slot = batch.pending_loads.popleft()
                        b = self._acquire_buf()
                        n_sqe = self._prep_expert_sqes(
                            batch.file_arg, batch.fixed_file, base_layer_off, expert, b, splits
                        )
                        batch.inflight_exp[b] = [expert, slot, splits]
                        batch.inflight_sqes += n_sqe
                        to_sub += n_sqe
                    if to_sub > 0:
                        if ssd_benchmark.tl_live:
                            ssd_benchmark.mark(f"ISSUE|{to_sub}")
                        ret = self.lib.uring_submit(self.ring, to_sub)
                        if ssd_benchmark.tl_live:
                            ssd_benchmark.mark("SUBMITTED")
                        if ret < 0:
                            raise OSError(f"io_uring_submit refill failed: {ret}")
                    if metrics is not None:
                        metrics.pager_submit_seconds += perf_counter() - ts0

        # GPU-side stream barrier: subsequent MoE GEMM on default stream waits for copy_stream without blocking CPU.
        tf1 = perf_counter() if metrics is not None else 0.0
        torch.cuda.current_stream(self.device).wait_stream(self.copy_stream)
        if metrics is not None:
            metrics.pager_slot_fill_host_seconds += perf_counter() - tf1
        return completed_loads, completed_bytes

    def cancel(self, batch: UringReadBatch):
        while batch.inflight_sqes > 0:
            got = self.lib.uring_wait_batch(self.ring, self._tags, self._res, 64, 1)
            if got <= 0:
                break
            batch.inflight_sqes -= got
            for k in range(got):
                b = int(self._tags[k]) & 0xFFFF
                st = batch.inflight_exp.get(b)
                if st is not None:
                    st[2] -= 1
                    if st[2] == 0:
                        batch.inflight_exp.pop(b, None)
                        self.free_bufs.append(b)
        batch.pending_loads.clear()

    def close(self):
        if self.ring:
            self.lib.uring_destroy(self.ring)
            self.ring = None
        for fd, _, _ in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()


_ENGINE_CACHE: dict[tuple[int, str], UringPinnedEngine] = {}


def get_engine(depth: int, device: torch.device) -> UringPinnedEngine:
    key = (depth, str(device))
    eng = _ENGINE_CACHE.get(key)
    if eng is None:
        eng = UringPinnedEngine(depth=depth, device=device)
        atexit.register(eng.close)
        _ENGINE_CACHE[key] = eng
    return eng


class BF16UringExpertStore(SSDExpertStore):
    """Drop-in replacement for ParallelExpertStore using 9.00 MiB contiguous experts.bin + SQPOLL io_uring + Pinned async fill."""

    def __init__(self, model_dir, layer, num_experts, slots):
        pack_root = os.environ.get("SDAR_BF16_PACK_ROOT")
        if not pack_root:
            raise RuntimeError("Set SDAR_BF16_PACK_ROOT to use BF16UringExpertStore")
        if layer.w13_weight.dtype != torch.bfloat16 or layer.w2_weight.dtype != torch.bfloat16:
            raise RuntimeError(f"Expected BF16 slots, got {layer.w13_weight.dtype}")
        if tuple(layer.w13_weight.shape) != (slots, 2 * INTERMEDIATE, HIDDEN):
            raise RuntimeError(f"Unexpected w13_weight shape: {tuple(layer.w13_weight.shape)}")
        if tuple(layer.w2_weight.shape) != (slots, HIDDEN, INTERMEDIATE):
            raise RuntimeError(f"Unexpected w2_weight shape: {tuple(layer.w2_weight.shape)}")

        self.pack_path = load_bf16_pack(str(model_dir), pack_root)
        dio.note_shard(self.pack_path, (), TOTAL_BYTES)
        self.layer_id = layer.layer_id
        self.slots = slots
        self.num_experts = num_experts
        self.loads = 0
        self.bytes_read = 0
        self.depth = int(os.environ.get("SGLANG_EXPERT_READ_DEPTH", "4"))
        self.engine = get_engine(self.depth, layer.w13_weight.device)
        self.file_arg, self.fixed_file = self.engine.open_direct(self.pack_path)

    def page_in(self, layer, loads):
        if not loads:
            return
        batch = self.submit_loads(loads)
        self.wait_and_fill(layer, loads, batch)

    def submit_loads(self, loads, *, queue_all: bool = False):
        return self.engine.submit(self.file_arg, self.fixed_file, self.layer_id, loads, queue_all=queue_all)

    def wait_and_fill(self, layer, loads, batch):
        n_loads, n_bytes = self.engine.wait_and_fill(layer, batch)
        self.loads += n_loads
        self.bytes_read += n_bytes

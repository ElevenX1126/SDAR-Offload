"""Pager timing + BF16 Stage-1 (contiguous 9MiB + io_uring + Pinned async fill) wiring."""
import os
from functools import wraps
from time import perf_counter


def install(depth):
    from sglang.srt.layers.moe.paged_experts import method, ssd_benchmark

    original_init = ssd_benchmark.BatchMetrics.__init__

    def init(metrics):
        original_init(metrics)
        metrics.pager_read_service_seconds = 0.0
        metrics.pager_read_calls = 0
        metrics.pager_read_bytes = 0
        metrics.pager_buffer_seconds = 0.0
        metrics.pager_buffer_allocations = 0
        metrics.pager_slot_fill_host_seconds = 0.0
        metrics.pager_slot_fill_calls = 0
        metrics.pager_submit_seconds = 0.0
        metrics.pager_read_wait_seconds = 0.0

    ssd_benchmark.BatchMetrics.__init__ = init
    os.environ["SGLANG_EXPERT_READ_DEPTH"] = str(depth)
    if depth == 0:
        return

    if os.environ.get("SDAR_BF16_PACK_ROOT"):
        import bf16_uring_store
        method.SSDExpertStore = bf16_uring_store.BF16UringExpertStore
        return

    # Fallback to original parallel_store if SDAR_BF16_PACK_ROOT is not set
    import importlib.util
    orig_path = "/path/to/sdar-workspace/experiment/pager_timing.py"
    spec = importlib.util.spec_from_file_location("_orig_pager_timing", orig_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.install(depth)

"""Metrics collected inside the SGLang scheduler process."""

import json
import os
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from time import perf_counter

import torch


_timeline = os.getenv("SDAR_TL") == "1"
tl_live = False
_tl_index = 0

def mark(text):
    torch.cuda.nvtx.mark("JOINT|" + text)

local_mode = int(os.environ.get("SDAR_MOE_LOCAL", "0"))
assert local_mode in (0,1,2,3)
local_max = local_mode
local_warm = False
local_built = 0

class BatchMetrics:
    def __init__(self):
        self.local_mode = local_mode
        self.local_built = local_built
        self.local_cold = self.local_hot = self.local_single = 0
        self.layers = 0
        self.waves = 0
        self.multiwave_layers = 0
        self.expert_loads = 0
        self.expert_requests = 0
        self.page_in_seconds = 0.0
        self.hit_first_eligible_layers = 0
        self.hit_first_split_layers = 0
        self.pager_buffered_reads = 0
        self.events = []
        self.spec_events = []
        self.target_verifies = 0
        self.target_verify_rows = 0
        self.remaining_masks = []
        self.fused_pairs = 0
        self.graph_replays = 0
        self.opt5a_fast_layers = 0
        self.opt5a_fallback_layers = 0
        self.opt5a_route_rows = 0
        self.opt5a_tie_layers = 0
        self.opt5a_tie_rows = 0
        self.opt5a_tie_seconds = 0.0
        if os.environ.get("SDAR_TRACE_ROUTES") == "1":
            self.routes = []
            self.route_logits = []


_batch_metrics = None
_policies = []
_request_id = None
_device_stat = None
_pending_logits = None
decode_active = False

# Reusable CUDA event pool for wave_execution() (reset at start of each measure_batch).
_wave_event_pool = []
_wave_event_cursor = 0


def note_hit_first_layer(split):
    if _batch_metrics is not None:
        _batch_metrics.hit_first_eligible_layers += 1
        _batch_metrics.hit_first_split_layers += int(split)


def note_pager_buffered_read():
    if _batch_metrics is not None:
        _batch_metrics.pager_buffered_reads += 1


def register_policy(policy, num_experts):
    _policies.append((policy, num_experts))


def note_denoise(remaining):
    if _batch_metrics is not None:
        _batch_metrics.remaining_masks.append(remaining)
    return [count == 0 for count in remaining]


def route_trace_enabled():
    return _batch_metrics is not None and hasattr(_batch_metrics, "routes")


def note_fused_pair():
    if _batch_metrics is not None:
        _batch_metrics.fused_pairs += 1


def note_graph_replay():
    if _batch_metrics is not None:
        _batch_metrics.graph_replays += 1


def note_opt5a_path(used_fast: bool):
    if _batch_metrics is not None:
        if used_fast:
            _batch_metrics.opt5a_fast_layers += 1
        else:
            _batch_metrics.opt5a_fallback_layers += 1


def note_opt5a_tie(total_rows: int, tie_rows: int, tie_seconds: float):
    if _batch_metrics is not None:
        _batch_metrics.opt5a_route_rows += total_rows
        if tie_rows > 0:
            _batch_metrics.opt5a_tie_layers += 1
            _batch_metrics.opt5a_tie_rows += tie_rows
            _batch_metrics.opt5a_tie_seconds += tie_seconds


def note_logits(logits):
    """Record the full router logits [T, E] of the current MoE layer.

    Called from the model forward right after the gate and before top-k.  The
    executor's ``consume_logits`` pops it in the same layer's forward.
    """
    global _pending_logits
    if route_trace_enabled():
        _pending_logits = logits.detach().clone()
    else:
        _pending_logits = logits.detach()


def consume_logits():
    """Pop and return the pending router logits (set by ``note_logits``)."""
    global _pending_logits
    lg = _pending_logits
    _pending_logits = None
    return lg


def note_route(
    waves,
    layer_id,
    distinct,
    *,
    topk_ids=None,
    resident_before=None,
    resident_after=None,
    logits=None,
):
    if route_trace_enabled():
        _batch_metrics.routes.append(
            {
                "layer_id": layer_id,
                # Keep the small tensor on device until measure_batch has synchronized.
                "topk_ids": topk_ids.detach().clone(),
                "distinct": list(distinct),
                "waves": [
                    {
                        "experts": list(wave.experts),
                        "slots": list(wave.slots),
                        "loads": [list(pair) for pair in wave.loads],
                    }
                    for wave in waves
                ],
                # Ordered least-recently-used first.
                "resident_before": [list(pair) for pair in resident_before],
                "resident_after": [list(pair) for pair in resident_after],
            }
        )
        # Clone immediately: under BreakableCUDAGraph, router_logits lives in a shared
        # graph mempool whose buffer is reused by later layers before measure_batch ends.
        _batch_metrics.route_logits.append(
            logits.detach().clone() if logits is not None else None
        )
    if _batch_metrics is not None:
        _batch_metrics.layers += 1
        _batch_metrics.waves += len(waves)
        _batch_metrics.multiwave_layers += len(waves) > 1
        _batch_metrics.expert_loads += sum(len(wave.loads) for wave in waves)
        _batch_metrics.expert_requests += sum(len(wave.experts) for wave in waves)


@contextmanager
def page_in():
    start = perf_counter()
    yield
    if _batch_metrics is not None:
        _batch_metrics.page_in_seconds += perf_counter() - start


@contextmanager
def wave_execution():
    global _wave_event_cursor
    if _batch_metrics is None:
        yield
        return
    idx = _wave_event_cursor
    _wave_event_cursor = idx + 1
    if idx < len(_wave_event_pool):
        start, end = _wave_event_pool[idx]
    else:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        _wave_event_pool.append((start, end))
    start.record()
    yield
    end.record()
    _batch_metrics.events.append((start, end))


@contextmanager
def spec_stage(name):
    if _batch_metrics is None:
        yield
        return
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    yield
    end.record()
    _batch_metrics.spec_events.append((name, start, end))


def measure_verify(fn):
    @wraps(fn)
    def wrapped(self, batch, *args, **kwargs):
        if _batch_metrics is not None:
            _batch_metrics.target_verifies += 1
            _batch_metrics.target_verify_rows += batch.spec_info.draft_token.numel()
        with spec_stage("verify"):
            return fn(self, batch, *args, **kwargs)

    return wrapped


def snapshot():
    for line in Path("/proc/self/io").read_text().splitlines():
        if line.startswith("read_bytes:"):
            process = int(line.split()[1])
            break
    else:
        raise OSError("Missing process read_bytes counter")
    sectors = int(_device_stat.read_text().split()[2])
    return process, sectors * 512


def measure_batch(fn):
    @wraps(fn)
    def wrapped(self, batch, *args, **kwargs):
        global _batch_metrics, _request_id, _device_stat, decode_active, _wave_event_cursor
        if len(batch.reqs) != 1 or not _policies:
            return fn(self, batch, *args, **kwargs)
        req = batch.reqs[0]
        rid = req.rid
        if _request_id != rid:
            for policy, expert_count in _policies:
                policy.resident.clear()
                policy.resident.update(
                    (expert_count + slot, slot) for slot in range(policy.num_slots)
                )
            _request_id = rid
        if batch.forward_mode.is_dllm_extend():
            end = req.dllm_block_offset + batch.dllm_config.block_size
            phase = "prefill" if end <= len(req.origin_input_ids) else "decode"
        else:
            phase = (
                "decode"
                if batch.forward_mode.is_decode() or batch.forward_mode.is_target_verify()
                else "prefill"
            )
        global local_warm, local_mode
        if not rid.startswith("measure-"):
            local_warm = rid == "warmup" and phase=="decode"
            decode_active = phase == "decode"
            try:
                return fn(self, batch, *args, **kwargs)
            finally:
                decode_active = False
                local_warm = False
        if "-gmode" in rid:
            local_mode = int(rid.split("-gmode")[-1][0])
            assert 0<=local_mode<=local_max
        if _device_stat is None:
            _device_stat = Path(os.environ["EXPERT_BENCH_DEVICE_STAT"])
        global tl_live, _tl_index
        if _timeline and phase == "decode":
            _tl_index += 1
            if _tl_index == 5:
                torch.cuda.cudart().cudaProfilerStart()
            tl_live = 5 <= _tl_index <= 20
            if tl_live:
                mark(f"FW|{_tl_index}")
        metrics = BatchMetrics()
        torch.cuda.synchronize()
        _wave_event_cursor = 0
        io_start = snapshot()
        start = perf_counter()
        _batch_metrics = metrics
        decode_active = phase == "decode"
        try:
            result = fn(self, batch, *args, **kwargs)
            torch.cuda.synchronize()
            seconds = perf_counter() - start
            io_end = snapshot()
            if tl_live:
                mark("END")
                tl_live = False
                if _tl_index == 20:
                    torch.cuda.cudart().cudaProfilerStop()
        finally:
            decode_active = False
            _batch_metrics = None
        if hasattr(metrics, "routes"):
            # The model forward is complete, so this does not add a per-layer sync.
            for route in metrics.routes:
                route["topk_ids"] = route["topk_ids"].cpu().tolist()
        if hasattr(metrics, "route_logits") and metrics.route_logits:
            # Variable T across phases (prefill ~40 / denoise 4 / fused 8), so append
            # each route's [T, E] fp32 tensor raw and record the byte offset + shape.
            logits_path = os.environ["EXPERT_BENCH_STEPS"] + ".logits.bin"
            with open(logits_path, "ab") as f:
                for route, lt in zip(metrics.routes, metrics.route_logits):
                    if lt is None:
                        route["logits_offset"] = None
                        route["logits_shape"] = None
                        continue
                    arr = lt.detach().cpu().float().numpy()  # [T, E] fp32
                    route["logits_offset"] = f.tell()
                    route["logits_shape"] = list(arr.shape)
                    f.write(arr.tobytes())
            del metrics.route_logits
        wave_ms = sum(start.elapsed_time(end) for start, end in metrics.events)
        record = vars(metrics).copy()
        del record["events"]
        del record["spec_events"]
        for name, start, end in metrics.spec_events:
            key = f"spec_{name}_seconds"
            record[key] = record.get(key, 0) + start.elapsed_time(end) / 1000
        record.update(
            rid=rid, phase=phase, seconds=seconds, wave_execution_seconds=wave_ms / 1000,
            process_read_bytes=io_end[0] - io_start[0],
            device_read_bytes=io_end[1] - io_start[1],
        )
        with open(os.environ["EXPERT_BENCH_STEPS"], "a") as output:
            output.write(json.dumps(record) + "\n")
        return result

    return wrapped

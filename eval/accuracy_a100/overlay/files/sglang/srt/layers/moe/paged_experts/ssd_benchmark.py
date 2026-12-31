"""Metrics collected inside the SGLang scheduler process."""

import json
import os
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from time import perf_counter

import torch


class BatchMetrics:
    def __init__(self):
        self.layers = 0
        self.waves = 0
        self.multiwave_layers = 0
        self.expert_loads = 0
        self.expert_requests = 0
        self.page_in_seconds = 0.0
        self.events = []
        self.spec_events = []
        self.target_verifies = 0
        self.target_verify_rows = 0
        self.remaining_masks = []
        self.fused_pairs = 0
        if os.environ.get("SDAR_TRACE_ROUTES") == "1":
            self.routes = []
            self.route_logits = []


_batch_metrics = None
_policies = []
_request_id = None
_device_stat = None
_pending_logits = None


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


def note_logits(logits):
    """Record the full router logits [T, E] of the current MoE layer.

    Called from the model forward right after the gate and before top-k.  The
    executor's ``consume_logits`` pops it in the same layer's forward.
    """
    global _pending_logits
    _pending_logits = logits.detach().clone()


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
        _batch_metrics.route_logits.append(logits)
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
    if _batch_metrics is None:
        yield
        return
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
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
        global _batch_metrics, _request_id, _device_stat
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
        if not rid.startswith("measure-"):
            return fn(self, batch, *args, **kwargs)
        if batch.forward_mode.is_dllm_extend():
            end = req.dllm_block_offset + batch.dllm_config.block_size
            phase = "prefill" if end <= len(req.origin_input_ids) else "decode"
        else:
            phase = (
                "decode"
                if batch.forward_mode.is_decode() or batch.forward_mode.is_target_verify()
                else "prefill"
            )
        if _device_stat is None:
            _device_stat = Path(os.environ["EXPERT_BENCH_DEVICE_STAT"])
        metrics = BatchMetrics()
        torch.cuda.synchronize()
        io_start = snapshot()
        start = perf_counter()
        _batch_metrics = metrics
        try:
            result = fn(self, batch, *args, **kwargs)
            torch.cuda.synchronize()
            seconds = perf_counter() - start
            io_end = snapshot()
        finally:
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

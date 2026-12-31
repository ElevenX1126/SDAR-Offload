"""Zero-training cross-layer lookahead routing accuracy probe on A100 (1 GPU, 5 items).

Measures how accurately layer L's residual stream (Tap 1 before MoE_L, Tap 2 after MoE_L)
passed through layer L+1's post_attention_layernorm + gate predicts layer L+1's *actual*
missing experts chosen by cw2 + lambda=0.010 (and native top-8 missing experts).
"""

import json
import os
import signal
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import torch


def greedy_trace_predict(logits, resident, min_lam, cw=2.0, max_step=16):
    """Run greedy selection once down to min_lam, returning [(expert, gain/native_sum), ...]
    and native missing set so all stricter thresholds/caps are exact prefix slices."""
    T, E = logits.shape
    K = 8
    lc = logits.float().cpu()
    sc = torch.softmax(lc, dim=-1)
    top_idx = torch.topk(sc, K, dim=-1).indices.tolist()
    Ns = [set(row) for row in top_idx]
    row_w = torch.ones(T, dtype=sc.dtype)
    if T == 8 and cw != 1.0:
        row_w[:4] = cw
    native_sum = float(sum(float(sc[t, sorted(Ns[t])].sum()) for t in range(T) if Ns[t]))
    if native_sum <= 0.0:
        return [], set(), top_idx
    cands = sorted(set().union(*Ns) - resident) if any(Ns) else []
    pool = set(resident)
    thr = min_lam * native_sum
    trace = []
    for _ in range(max_step):
        rem = [e for e in cands if e not in pool]
        if not rem or not pool:
            break
        pt = torch.tensor(sorted(pool), dtype=torch.long)
        kk = min(K, pt.numel())
        if kk >= K:
            cut = sc[:, pt].topk(K, dim=-1).values[:, -1]
        else:
            cut = torch.full((T,), -1e9, dtype=sc.dtype)
        rem_t = torch.tensor(rem, dtype=torch.long)
        gain = (torch.clamp(sc[:, rem_t] - cut[:, None], min=0.0) * row_w[:, None]).sum(dim=0)
        j = int(torch.argmax(gain))
        g = float(gain[j])
        if g <= 0.0 or g <= thr:
            break
        pool.add(rem[j])
        trace.append((rem[j], g / native_sum))
    return trace, set().union(*Ns) - resident, top_idx


def probe_scheduler(*args, **kwargs):
    from sglang.srt.entrypoints.engine import run_scheduler_process
    from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
    from sglang.srt.layers.moe.paged_experts import method
    from sglang.srt.layers.moe.paged_experts import executor as exec_mod
    from sglang.srt.layers.moe.paged_experts.executor import EagerExecutor
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.models.sdar_moe import SDARMoeBlock, SDARMoeModel
    from backing_store import PinnedExpertStore

    out_path = Path(os.environ["PROBE_OUT_JSON"])
    base_lam = float(os.environ.get("SDAR_BOUNDARY_SWAP_LAMBDA", "0.010"))
    base_cw = float(os.environ.get("SDAR_LAMBDA_COMMIT_WEIGHT", "2.0"))

    init_executor = EagerExecutor.__init__
    orig_exec_run = EagerExecutor.run
    orig_run_batch = Scheduler.run_batch
    orig_block_fwd = SDARMoeBlock.forward
    orig_model_fwd = SDARMoeModel.forward

    policies = []
    model_layers_ref = [None]
    current_rid = [None]
    step_preds = {}
    is_decode_step = [False]
    decode_step_cnt = [0]

    stats = defaultdict(lambda: [0, 0, 0, 0])
    native_stats = defaultdict(lambda: [0, 0, 0])
    tok_stats = defaultdict(lambda: [0.0, 0])

    GATES = [
        ("lam1.0", base_lam * 1.0, None),
        ("lam1.5", base_lam * 1.5, None),
        ("lam2.0", base_lam * 2.0, None),
        ("lam3.0", base_lam * 3.0, None),
        ("lam1.0_cap1", base_lam * 1.0, 1),
        ("lam1.0_cap2", base_lam * 1.0, 2),
        ("lam1.5_cap2", base_lam * 1.5, 2),
    ]

    def layer_group(l):
        g = (l // 8) * 8
        return f"{g:02d}-{g+7:02d}"

    def dump_stats():
        payload = {
            "base_lam": base_lam,
            "base_cw": base_cw,
            "decode_steps": decode_step_cnt[0],
            "stats": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in stats.items()},
            "native_stats": {f"{k[0]}|{k[1]}": v for k, v in native_stats.items()},
            "tok_stats": {f"{k[0]}|{k[1]}": v for k, v in tok_stats.items()},
        }
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(out_path)

    def register(executor, *a, **k):
        init_executor(executor, *a, **k)
        policies.append((executor.policy, executor.num_experts))

    def wrapped_model_fwd(self, input_ids, positions, forward_batch, *a, **k):
        model_layers_ref[0] = self.layers
        step_preds.clear()
        T = int(input_ids.shape[0])
        is_decode_step[0] = (T in (4, 8))
        res = orig_model_fwd(self, input_ids, positions, forward_batch, *a, **k)
        if is_decode_step[0]:
            decode_step_cnt[0] += 1
            if decode_step_cnt[0] % 10 == 0:
                dump_stats()
        return res

    def wrapped_block_fwd(self, positions, hidden_states, forward_batch):
        if not is_decode_step[0] or model_layers_ref[0] is None:
            return orig_block_fwd(self, positions, hidden_states, forward_batch)

        lid = self.layer_id
        layers = model_layers_ref[0]
        next_layer = layers[lid + 1] if (lid + 1) < len(layers) else None

        hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch)
        if hidden_states.shape[0] != 0:
            hidden_states = self.self_attn(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)

        h_mid = residual_batch.written_residual(forward_batch)
        x_mlp_in = hidden_states

        if next_layer is not None and h_mid is not None:
            with torch.no_grad():
                t1_norm = next_layer.post_attention_layernorm(h_mid.clone())
                t1_logits, _ = next_layer.mlp.gate(t1_norm)
                t1_raw_logits, _ = next_layer.mlp.gate(x_mlp_in)
                step_preds[lid + 1] = {
                    "tap1_ln": t1_logits.detach().float().cpu(),
                    "tap1_raw": t1_raw_logits.detach().float().cpu(),
                }

        mlp_out = self.mlp(hidden_states, forward_batch=forward_batch)

        if next_layer is not None and h_mid is not None:
            with torch.no_grad():
                h_out = h_mid + mlp_out
                t2_norm = next_layer.post_attention_layernorm(h_out)
                t2_logits, _ = next_layer.mlp.gate(t2_norm)
                t2_raw_logits, _ = next_layer.mlp.gate(h_out)
                step_preds[lid + 1]["tap2_ln"] = t2_logits.detach().float().cpu()
                step_preds[lid + 1]["tap2_raw"] = t2_raw_logits.detach().float().cpu()

        hidden_states = self.ffn_boundary.finish(mlp_out, forward_batch)
        return hidden_states

    def wrapped_exec_run(self, layer, dispatch_output):
        lid = layer.layer_id
        preds = step_preds.pop(lid, None) if is_decode_step[0] else None
        resident_before = None
        if preds is not None:
            resident_before = {e for e in self.policy.resident if e < self.num_experts}

        out = orig_exec_run(self, layer, dispatch_output)

        if preds is not None and resident_before is not None:
            dec = getattr(exec_mod, "_LAST_DECISION", None)
            if dec is not None:
                actual_chosen = set(dec.get("chosen", []))
                T = int(dispatch_output.topk_output.topk_ids.shape[0])
                t_key = f"T{T}"
                g_key = layer_group(lid)
                native_ids = dispatch_output.topk_output.topk_ids.detach().cpu().tolist()
                actual_native_miss = {e for row in native_ids for e in row if 0 <= e < self.num_experts} - resident_before

                for tap_name, pred_logits in preds.items():
                    trace, pred_native_miss, pred_top8 = greedy_trace_predict(
                        pred_logits, resident_before, min_lam=base_lam, cw=base_cw
                    )
                    ov = sum(len(set(a) & set(b)) / 8.0 for a, b in zip(native_ids, pred_top8)) / len(native_ids)
                    ntp = len(pred_native_miss & actual_native_miss)
                    for gk in ("ALL", g_key, t_key):
                        tok_stats[(tap_name, gk)][0] += ov
                        tok_stats[(tap_name, gk)][1] += 1
                        nst = native_stats[(tap_name, gk)]
                        nst[0] += ntp
                        nst[1] += len(pred_native_miss)
                        nst[2] += len(actual_native_miss)

                    ac = len(actual_chosen)
                    for gname, glam, gcap in GATES:
                        # Exact prefix stop (since greedy stops at first gain <= glam)
                        pred_chosen = set()
                        for e, norm_g in trace:
                            if norm_g <= glam:
                                break
                            pred_chosen.add(e)
                            if gcap is not None and len(pred_chosen) >= gcap:
                                break
                        tp = len(pred_chosen & actual_chosen)
                        pc = len(pred_chosen)
                        for gk in ("ALL", g_key, t_key):
                            st = stats[(tap_name, gname, gk)]
                            st[0] += tp
                            st[1] += pc
                            st[2] += ac
                            st[3] += 1
        return out

    def audit_run_batch(scheduler, batch, *a, **k):
        (request,) = batch.reqs
        if request.rid != current_rid[0]:
            if current_rid[0] is not None:
                dump_stats()
            current_rid[0] = request.rid
            for policy, count in policies:
                policy.resident.clear()
                policy.resident.update((count + i, i) for i in range(policy.num_slots))
        return orig_run_batch(scheduler, batch, *a, **k)

    def _on_sigterm(signum, frame):
        try:
            dump_stats()
        finally:
            sys.exit(0)

    signal.signal(signal.SIGTERM, _on_sigterm)

    method.SSDExpertStore = PinnedExpertStore
    EagerExecutor.__init__ = register
    EagerExecutor.run = wrapped_exec_run
    SDARMoeModel.forward = wrapped_model_fwd
    SDARMoeBlock.forward = wrapped_block_fwd
    Scheduler.run_batch = audit_run_batch
    return run_scheduler_process(*args, **kwargs)


def main():
    model_dir = Path("/dev/shm/sdar-a100/models/SDAR-30B-A3B-Chat")
    code2_run = Path("/path/to/sdar-a100/runs/sdar-b4-cw2-lam010-th085-32-pinned-code2-dsw-4gpu-20261221-160056")
    three_run = Path("/path/to/sdar-a100/runs/sdar-b4-noswap-th085-32-pinned-3bench-dsw-4gpu-20261221-233223")
    out_json = Path("/path/to/sdar-a100/analysis/lookahead_probe_20261222.json")

    m_code = json.loads((code2_run / "manifest.json").read_text())
    m_three = json.loads((three_run / "manifest.json").read_text())

    picked = []
    for ds_prefix, m in [
        ("openai_humaneval/", m_code),
        ("sanitized_mbpp/", m_code),
        ("gsm8k/", m_three),
        ("math_prm800k_500/", m_three),
        ("IFEval/", m_three),
    ]:
        for it in m["items"]:
            if it["item_id"].startswith(ds_prefix):
                picked.append(it)
                break
    assert len(picked) == 5, f"Only picked {len(picked)}"
    print("Picked items:", [it["item_id"] for it in picked], flush=True)

    frozen = json.loads((code2_run / "frozen.json").read_text())
    options = dict(
        frozen["options"],
        model_path=str(model_dir),
        tokenizer_path=str(model_dir),
        dllm_algorithm_config=str(code2_run / "sdar-dllm.yaml"),
    )
    sampling = dict(m_code["sampling"])
    sampling["max_new_tokens"] = 256

    os.environ["PROBE_OUT_JSON"] = str(out_json)
    os.environ["SGLANG_SSD_EXPERT_OFFLOAD"] = "1"
    os.environ["SDAR_BOUNDARY_SWAP"] = "lam"
    os.environ["SDAR_BOUNDARY_SWAP_IMPL"] = "greedy"
    os.environ["SDAR_BOUNDARY_SWAP_LAMBDA"] = "0.010"
    os.environ["SDAR_LAMBDA_COMMIT_WEIGHT"] = "2.0"
    os.environ["SDAR_TRACE_ROUTES"] = "0"

    from run_case import stream_request
    from sglang.srt.entrypoints.engine import Engine

    Engine.run_scheduler_process_func = staticmethod(probe_scheduler)
    t0 = perf_counter()
    engine = Engine(**options)
    print(f"Engine ready in {perf_counter() - t0:.1f}s", flush=True)
    try:
        for i, it in enumerate(picked):
            ts = perf_counter()
            reply, timing = stream_request(engine, it["input_ids"], sampling, f"probe-{i}")
            print(
                f"[{i+1}/5] {it['item_id']}: out_tokens={len(reply['output_ids'])}, "
                f"wall={perf_counter()-ts:.1f}s",
                flush=True,
            )
        # 1 tiny flush request so item 5 triggers dump_stats on rid switch
        stream_request(engine, picked[0]["input_ids"][:16], dict(sampling, max_new_tokens=4), "probe-flush")
    finally:
        engine.shutdown()
    print(f"Done in {perf_counter() - t0:.1f}s, saved={out_json.exists()}", flush=True)


if __name__ == "__main__":
    main()

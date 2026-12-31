#!/usr/bin/env python3
"""Compare and report results of the All-In (LocalMoE + P0 GEMV + P1-B Fused MoE) validation & 4-arm ablation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_run(run_dir: Path) -> dict:
    req_path = run_dir / "requests.json"
    step_path = run_dir / "steps.jsonl"
    if not req_path.is_file() or not step_path.is_file():
        raise FileNotFoundError(f"Missing requests.json or steps.jsonl in {run_dir}")

    rj = json.loads(req_path.read_text())
    reqs = rj["requests"] if isinstance(rj, dict) and "requests" in rj else rj
    steps = [json.loads(l) for l in step_path.read_text().splitlines() if l.strip()]

    m_reqs = [r for r in reqs if str(r.get("rid", "")).startswith("measure-")]
    dec_steps = [
        s for s in steps
        if s.get("phase") == "decode" and str(s.get("rid", "")).startswith("measure-")
    ]

    toks = sum(len(r.get("output_ids", [])) for r in m_reqs)
    wall = sum(float(r.get("wall_seconds", 0.0)) for r in m_reqs)
    dec_s = sum(float(s.get("seconds", 0.0)) for s in dec_steps)
    pi_s = sum(float(s.get("page_in_seconds", 0.0)) for s in dec_steps)
    wait_s = sum(float(s.get("pager_read_wait_seconds", 0.0)) for s in dec_steps)
    fill_s = sum(float(s.get("pager_slot_fill_host_seconds", 0.0)) for s in dec_steps)
    sub_s = sum(float(s.get("pager_submit_seconds", 0.0)) for s in dec_steps)
    wv_s = sum(float(s.get("wave_execution_seconds", 0.0)) for s in dec_steps)
    fw = len(dec_steps)
    loads = sum(int(s.get("expert_loads", 0)) for s in dec_steps)
    dev_b = sum(int(s.get("device_read_bytes", 0)) for s in dec_steps)
    app_b = sum(int(s.get("pager_read_bytes", 0)) for s in dec_steps)
    buf = sum(int(s.get("pager_buffered_reads", 0)) for s in dec_steps)
    gr = sum(int(s.get("graph_replays", 0)) for s in dec_steps)
    l_hot = sum(int(s.get("local_hot", 0)) for s in dec_steps)
    l_cold = sum(int(s.get("local_cold", 0)) for s in dec_steps)
    l_single = sum(int(s.get("local_single", 0)) for s in dec_steps)

    # T=4 vs T=8 split via expert_requests / (48 * 8)
    by_t = {}
    for s in dec_steps:
        layers = int(s.get("layers", 48)) or 48
        t = int(round(int(s.get("expert_requests", 0)) / (layers * 8)))
        b = by_t.setdefault(t, {"fw": 0, "sec": 0.0, "pi": 0.0, "wv": 0.0, "gr": 0})
        b["fw"] += 1
        b["sec"] += float(s.get("seconds", 0.0))
        b["pi"] += float(s.get("page_in_seconds", 0.0))
        b["wv"] += float(s.get("wave_execution_seconds", 0.0))
        b["gr"] += int(s.get("graph_replays", 0))

    items = {}
    texts = {}
    for r in m_reqs:
        iid = r.get("item_id", r.get("rid"))
        items[iid] = r.get("output_ids", [])
        texts[iid] = r.get("text", "")

    log_path = run_dir.with_suffix(".log")
    gb10_logs = []
    if log_path.is_file():
        for line in log_path.read_text(errors="ignore").splitlines():
            if "[GB10-OPS]" in line or "[OPT5B-BCG] captured" in line:
                gb10_logs.append(line.strip())

    return {
        "n": len(m_reqs),
        "toks": toks,
        "fw": fw,
        "tpf": toks / fw if fw else 0.0,
        "dec_tps": toks / dec_s if dec_s else 0.0,
        "e2e_tps": toks / wall if wall else 0.0,
        "ms_fw": (dec_s / fw * 1000.0) if fw else 0.0,
        "pi_ms": (pi_s / fw * 1000.0) if fw else 0.0,
        "wait_ms": (wait_s / fw * 1000.0) if fw else 0.0,
        "fill_ms": (fill_s / fw * 1000.0) if fw else 0.0,
        "sub_ms": (sub_s / fw * 1000.0) if fw else 0.0,
        "wv_ms": (wv_s / fw * 1000.0) if fw else 0.0,
        "oth_ms": ((dec_s - pi_s - wv_s) / fw * 1000.0) if fw else 0.0,
        "loads": loads,
        "ld_tok": loads / toks if toks else 0.0,
        "dev_over_app": (dev_b / app_b) if app_b else 1.0,
        "buf": buf,
        "gr": gr,
        "local_hot": l_hot,
        "local_cold": l_cold,
        "local_single": l_single,
        "by_t": by_t,
        "items": items,
        "texts": texts,
        "gb10_logs": gb10_logs,
    }


def compare_items(base_items: dict, cand_items: dict) -> tuple[int, int, list]:
    exact = 0
    total = 0
    diffs = []
    for k in sorted(base_items):
        if k not in cand_items:
            continue
        total += 1
        a, b = base_items[k], cand_items[k]
        if a == b:
            exact += 1
        else:
            first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            diffs.append((k, len(a), len(b), first))
    return exact, total, diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--mode", choices=["verify64", "bench8"], required=True)
    args = ap.parse_args()
    root = Path(args.run_root)

    if args.mode == "verify64":
        print("==================== STEP 1: 64-TOKEN ALL-IN VERIFICATION ====================")
        for model in ("ar", "s2"):
            b = load_run(root / f"v64_{model}_base")
            a = load_run(root / f"v64_{model}_allin")
            ex, tot, diffs = compare_items(b["items"], a["items"])
            print(f"\n[{model.upper()}] Base vs AllIn (LocalMoE=3 + P0 GEMV + P1-B Fused MoE):")
            print(f"  Output exact : {ex}/{tot} | diffs={diffs}")
            print(f"  Loads        : base={b['loads']} vs allin={a['loads']} (delta={a['loads']-b['loads']:+d})")
            print(f"  Integrity    : dev/app={a['dev_over_app']:.6f} | buf={a['buf']} | gr={a['gr']}/{a['fw']}")
            print(f"  LocalMoE hits: hot={a['local_hot']} cold={a['local_cold']} single={a['local_single']}")
            print(
                f"  Speed (64tok): {b['dec_tps']:.3f} -> {a['dec_tps']:.3f} tok/s "
                f"({b['ms_fw']:.2f} -> {a['ms_fw']:.2f} ms/fw, {a['ms_fw']-b['ms_fw']:+.2f} ms) | "
                f"pi: {b['pi_ms']:.1f}->{a['pi_ms']:.1f} wv: {b['wv_ms']:.1f}->{a['wv_ms']:.1f} oth: {b['oth_ms']:.1f}->{a['oth_ms']:.1f}"
            )
            print("  Active logs  :")
            for line in a["gb10_logs"]:
                print(f"    {line}")
            assert a["buf"] == 0, f"Buffered read fallback detected in {model}!"
            assert 0.99 <= a["dev_over_app"] <= 1.01, f"O_DIRECT dev/app out of range: {a['dev_over_app']}"
            assert a["local_cold"] > 0 and a["local_hot"] > 0, f"LocalMoE not active in {model}!"
            assert any("P0 Dense Linear" in l for l in a["gb10_logs"]), f"P0 GEMV not active in {model}!"
            assert any("P0 LM_Head" in l for l in a["gb10_logs"]), f"P0 LM_Head not active in {model}!"
            assert any("P1-B 32-Slot Fused MoE" in l for l in a["gb10_logs"]), f"P1-B MoE not active in {model}!"
        print("\n[PASS] Step 1 64-token All-In verification passed all runtime/O_DIRECT/kernel-activation checks!")
    else:
        print("==================== STEP 2: 8-ITEM x 128-TOK 4-ARM ABLATION ====================")
        arms = [
            ("A_base", "Base (49-seg Graph + Hit-First)"),
            ("B_local", "+ Codex LocalMoE (gmode=3)"),
            ("C_local_p0", "+ LocalMoE + P0 Dense GEMV"),
            ("D_allin", "+ LocalMoE + P0 + P1-B Fused MoE"),
        ]
        summary = {}
        for model in ("ar", "s2"):
            print(f"\n-------------------- {model.upper()} (8 items x 128 tok, BF16 + 32 slots) --------------------")
            base = None
            summary[model] = {}
            for key, label in arms:
                d = load_run(root / f"b8_{model}_{key}")
                summary[model][key] = d
                if base is None:
                    base = d
                ex, tot, diffs = compare_items(base["items"], d["items"])
                dms = d["ms_fw"] - base["ms_fw"]
                dpct = (d["dec_tps"] / base["dec_tps"] - 1.0) * 100.0
                print(
                    f"  {key:11s} | {d['dec_tps']:6.3f} tok/s ({dpct:+5.2f}%) | "
                    f"ms/fw={d['ms_fw']:6.2f} ({dms:+6.2f}ms) | "
                    f"pi={d['pi_ms']:5.1f} (w={d['wait_ms']:5.1f} f={d['fill_ms']:3.1f} sb={d['sub_ms']:3.1f}) "
                    f"wv={d['wv_ms']:4.1f} oth={d['oth_ms']:5.1f} | "
                    f"ld/t={d['ld_tok']:5.2f} exact={ex}/{tot} dev/app={d['dev_over_app']:.4f} buf={d['buf']}"
                )
                if model == "s2":
                    t4 = d["by_t"].get(4)
                    t8 = d["by_t"].get(8)
                    if t4 and t8:
                        print(
                            f"              T=4(fw={t4['fw']},gr={t4['gr']}): {t4['sec']/t4['fw']*1000:6.2f}ms "
                            f"(pi={t4['pi']/t4['fw']*1000:5.1f} wv={t4['wv']/t4['fw']*1000:4.1f}) | "
                            f"T=8(fw={t8['fw']},gr={t8['gr']}): {t8['sec']/t8['fw']*1000:6.2f}ms "
                            f"(pi={t8['pi']/t8['fw']*1000:5.1f} wv={t8['wv']/t8['fw']*1000:4.1f})"
                        )
        print("\n-------------------- S2 / AR SPEEDUP RATIO --------------------")
        for key, label in arms:
            ar_t = summary["ar"][key]["dec_tps"]
            s2_t = summary["s2"][key]["dec_tps"]
            print(f"  {key:11s} ({label:32s}): {s2_t:.3f} / {ar_t:.3f} = {s2_t/ar_t:.3f}x ({(s2_t/ar_t-1)*100:+.1f}%)")


if __name__ == "__main__":
    main()

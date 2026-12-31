#!/usr/bin/env python3
"""MT-Bench 80-item Natural EOS Report: v2 (12/24) vs G0 (12/29) vs Pure G3 (12/30) vs D_allin (12/30)."""

from __future__ import annotations

import json
import os
from pathlib import Path

BASE = Path(os.environ.get("SDAR_RUNS_ROOT", "/path/to/sdar-workspace/runs"))
D24 = BASE / "mtbench80-s2-ar-20261224"
D29 = BASE / "mtbench80-bf16-opt-20261229"
DG3 = BASE / "mtbench80-bf16-g3-20261230"
D30 = BASE / "mtbench80-bf16-allin-20261230"

CATS = [
    ("writing", 81, 90),
    ("roleplay", 91, 100),
    ("reasoning", 101, 110),
    ("math", 111, 120),
    ("coding", 121, 130),
    ("extraction", 131, 140),
    ("stem", 141, 150),
    ("humanities", 151, 160),
]


def _item_qid(item_id: str) -> int:
    tail = str(item_id).rsplit("/", 1)[-1].rsplit("_", 1)[-1]
    digits = "".join(ch for ch in tail if ch.isdigit())
    return int(digits) if digits else -1


def load_arm(run_dir: Path, arm: str) -> dict:
    ad = run_dir / arm
    rj = json.loads((ad / "requests.json").read_text())
    reqs = rj["requests"] if isinstance(rj, dict) and "requests" in rj else rj
    m_reqs = [r for r in reqs if str(r.get("rid", "")).startswith("measure-")]
    steps = [json.loads(l) for l in (ad / "steps.jsonl").read_text().splitlines() if l.strip()]
    dec_steps = [s for s in steps if s.get("phase") == "decode" and str(s.get("rid", "")).startswith("measure-")]
    pre_steps = [s for s in steps if s.get("phase") == "prefill" and str(s.get("rid", "")).startswith("measure-")]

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
    ef = sum(int(s.get("eager_fallbacks", 0)) for s in dec_steps)
    pre_gr = sum(int(s.get("graph_replays", 0)) for s in pre_steps)
    l_hot = sum(int(s.get("local_hot", 0)) for s in dec_steps)
    l_cold = sum(int(s.get("local_cold", 0)) for s in dec_steps)
    l_single = sum(int(s.get("local_single", 0)) for s in dec_steps)
    max_init_res = max((float(s.get("initial_resident_ratio", 0.0)) for s in pre_steps), default=0.0)

    rid2item = {r["rid"]: r.get("item_id", r["rid"]) for r in m_reqs}
    item_dec_s: dict[str, float] = {}
    for s in dec_steps:
        iid = rid2item.get(s.get("rid"))
        if iid is not None:
            item_dec_s[iid] = item_dec_s.get(iid, 0.0) + float(s.get("seconds", 0.0))

    items = {}
    cat_toks = {c: 0 for c, _, _ in CATS}
    cat_secs = {c: 0.0 for c, _, _ in CATS}
    for r in m_reqs:
        iid = r.get("item_id", r["rid"])
        ids = r.get("output_ids", [])
        items[iid] = {"ids": ids, "dec_s": item_dec_s.get(iid, 0.0)}
        qid = _item_qid(iid)
        for cname, lo, hi in CATS:
            if lo <= qid <= hi:
                cat_toks[cname] += len(ids)
                cat_secs[cname] += item_dec_s.get(iid, 0.0)
                break

    cat_tps = {c: (cat_toks[c] / cat_secs[c] if cat_secs[c] else 0.0) for c, _, _ in CATS}
    misc_s = max(0.0, pi_s - wait_s - fill_s - sub_s)
    gib = app_b / (1024 ** 3)
    return {
        "toks": toks,
        "fw": fw,
        "tpf": toks / fw if fw else 0.0,
        "dec_tps": toks / dec_s if dec_s else 0.0,
        "e2e_tps": toks / wall if wall else 0.0,
        "ms_tok": (dec_s / toks * 1000.0) if toks else 0.0,
        "ms_fw": (dec_s / fw * 1000.0) if fw else 0.0,
        "pi": (pi_s / fw * 1000.0) if fw else 0.0,
        "w": (wait_s / fw * 1000.0) if fw else 0.0,
        "f": (fill_s / fw * 1000.0) if fw else 0.0,
        "sb": (sub_s / fw * 1000.0) if fw else 0.0,
        "m": (misc_s / fw * 1000.0) if fw else 0.0,
        "wv": (wv_s / fw * 1000.0) if fw else 0.0,
        "oth": ((dec_s - pi_s - wv_s) / fw * 1000.0) if fw else 0.0,
        "gr": gr,
        "ef": ef,
        "pre_gr": pre_gr,
        "bw_pi": (gib / pi_s) if pi_s else 0.0,
        "bw_w": (gib / wait_s) if wait_s else 0.0,
        "ld_tok": loads / toks if toks else 0.0,
        "dev_app": (dev_b / app_b) if app_b else 1.0,
        "buf": buf,
        "max_init_res": max_init_res,
        "l_hot": l_hot,
        "l_cold": l_cold,
        "l_single": l_single,
        "items": items,
        "cat_tps": cat_tps,
    }


def fmt_row(label: str, d: dict) -> str:
    return (
        f"  {label:<16} | tok={d['toks']:5d} fw={d['fw']:5d} tpf={d['tpf']:.3f} | "
        f"dec={d['dec_tps']:6.3f} tok/s e2e={d['e2e_tps']:6.3f} tok/s | "
        f"ms/tok={d['ms_tok']:6.2f} ms/fw={d['ms_fw']:6.2f} | "
        f"pi={d['pi']:6.2f} (w={d['w']:5.1f} f={d['f']:4.1f} sb={d['sb']:4.1f} m={d['m']:3.1f}) "
        f"wv={d['wv']:4.1f} oth={d['oth']:5.1f} | "
        f"gr={d['gr']:5d} ef={d['ef']:5d} bw_pi={d['bw_pi']:.2f} bw_w={d['bw_w']:.2f} ld/tok={d['ld_tok']:.2f}"
    )


def step_loads_parity(d_ref: Path, d_cur: Path, arm: str) -> tuple[int, int]:
    def per_item_loads(run_dir: Path) -> dict[str, list[int]]:
        ad = run_dir / arm
        rj = json.loads((ad / "requests.json").read_text())
        rid2item = {r["rid"]: r["item_id"] for r in rj["requests"] if str(r.get("rid", "")).startswith("measure-")}
        out: dict[str, list[int]] = {}
        for line in (ad / "steps.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            s = json.loads(line)
            if s.get("phase") == "decode" and s.get("rid") in rid2item:
                out.setdefault(rid2item[s["rid"]], []).append(int(s.get("expert_loads", 0)))
        return out

    a, b = per_item_loads(d_ref), per_item_loads(d_cur)
    eq = sum(1 for k in a if a.get(k) == b.get(k))
    return eq, len(a)


def main():
    res = {}
    for arm in ("ar", "s2"):
        d24 = load_arm(D24, arm)
        d29 = load_arm(D29, arm)
        dg3 = load_arm(DG3, arm)
        d30 = load_arm(D30, arm)
        res[arm] = (d24, d29, dg3, d30)

        ex24 = sum(1 for k in d24["items"] if d24["items"][k]["ids"] == dg3["items"][k]["ids"])
        ex29 = sum(1 for k in d29["items"] if d29["items"][k]["ids"] == dg3["items"][k]["ids"])
        sl24, n24 = step_loads_parity(D24, DG3, arm)
        sl29, n29 = step_loads_parity(D29, DG3, arm)

        print(f"\n==================== {arm.upper()} FULL MT-BENCH 80 (Pure G3 vs 12/24, 12/29, D_allin) ====================")
        print(f"  Integrity   : max_init_res={dg3['max_init_res']:.4f} | dev/app={dg3['dev_app']:.6f} | buf={dg3['buf']} | prefill_gr={dg3['pre_gr']}/80")
        print(f"  LocalMoE G3 : hot={dg3['l_hot']} cold={dg3['l_cold']} single={dg3['l_single']}")
        print(f"  0-ULP Parity: vs12/24 output_ids={ex24}/80 step_loads={sl24}/{n24} | vs12/29 output_ids={ex29}/80 step_loads={sl29}/{n29}")
        print(fmt_row("12/24 Old BF16", d24))
        print(fmt_row("12/29 A_base", d29))
        print(fmt_row("12/30 Pure G3", dg3))
        print(fmt_row("12/30 D_allin", d30))
        print(
            f"  G3 vs 12/24 : decode {(dg3['dec_tps']/d24['dec_tps']-1)*100:+.2f}% ({dg3['dec_tps']/d24['dec_tps']:.3f}x), "
            f"e2e {(dg3['e2e_tps']/d24['e2e_tps']-1)*100:+.2f}% ({dg3['e2e_tps']/d24['e2e_tps']:.3f}x), "
            f"ms/fw {dg3['ms_fw']-d24['ms_fw']:+.2f} ms"
        )
        print(
            f"  G3 vs 12/29 : decode {(dg3['dec_tps']/d29['dec_tps']-1)*100:+.2f}% ({dg3['dec_tps']/d29['dec_tps']:.3f}x), "
            f"e2e {(dg3['e2e_tps']/d29['e2e_tps']-1)*100:+.2f}% ({dg3['e2e_tps']/d29['e2e_tps']:.3f}x), "
            f"ms/fw {dg3['ms_fw']-d29['ms_fw']:+.2f} ms | wv+oth: {d29['wv']+d29['oth']:.1f}->{dg3['wv']+dg3['oth']:.1f} ({(dg3['wv']+dg3['oth'])-(d29['wv']+d29['oth']):+.1f} ms)"
        )

    print("\n==================== S2 / AR RATIO (FULL 80 ITEMS) ====================")
    for idx, label in [(0, "12/24 Old BF16"), (1, "12/29 A_base"), (2, "12/30 Pure G3"), (3, "12/30 D_allin")]:
        a, s = res["ar"][idx], res["s2"][idx]
        print(
            f"  {label:<16}: decode {s['dec_tps']:.3f} / {a['dec_tps']:.3f} = {s['dec_tps']/a['dec_tps']:.3f}x ({(s['dec_tps']/a['dec_tps']-1)*100:+.2f}%) | "
            f"e2e {s['e2e_tps']:.3f} / {a['e2e_tps']:.3f} = {s['e2e_tps']/a['e2e_tps']:.3f}x"
        )

    print("\n==================== BY 8 MT-BENCH CATEGORIES (10 items each) ====================")
    print("  Category     | AR 12/24  AR 12/29  AR G3   (vs29) | S2 12/24  S2 12/29  S2 G3   (vs29) | S2/AR G3")
    for cname, _, _ in CATS:
        a24, a29, ag3, _ = [x["cat_tps"][cname] for x in res["ar"]]
        s24, s29, sg3, _ = [x["cat_tps"][cname] for x in res["s2"]]
        print(
            f"  {cname:<12} | {a24:8.3f}  {a29:8.3f}  {ag3:6.3f} ({(ag3/a29-1)*100:+5.1f}%) | "
            f"{s24:8.3f}  {s29:8.3f}  {sg3:6.3f} ({(sg3/s29-1)*100:+5.1f}%) | {sg3/ag3:7.3f}x"
        )


if __name__ == "__main__":
    main()

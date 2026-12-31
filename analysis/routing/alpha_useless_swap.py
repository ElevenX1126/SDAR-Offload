"""Offline replay: how many alpha boundary_swap substitutions are 'useless'.

A substitution (row t: missing expert e -> resident c) saves a load only if no other row
in the same layer-forward still routes to e.  If e is still in the final union it is loaded
anyway, so the substitution costs accuracy and saves nothing ("useless").

Trace: 11/30 three-request fused b4 0.80 trace with router logits (native routes, 64 slots).
Replay: per-layer LRU with K slots, reset per request, prefill routes native, decode routes
rewritten by alpha (DENOISE=1: all rows of T=8 and T=4 decode forwards), wave plan as in
executor (demand sorted by id, residents first, chunks of K).  The native trajectory and
logits are frozen (routing changes do not feed back into hidden states).

Variants: native | alpha | alpha+undo (useless substitutions reverted to native).
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

TRACE = Path(sys.argv[1])
EXCLUDE = set(sys.argv[3].split(",")) if len(sys.argv) > 3 and sys.argv[3] else set()
RECORDED = {}  # rid -> recorded decode loads (validation)
BLOCK, TOPK, LAYERS, E = 4, 8, 48, 128


def load():
    raw = np.fromfile(TRACE / "steps.jsonl.logits.bin", dtype=np.float32)
    by_rid = defaultdict(list)
    for line in open(TRACE / "steps.jsonl"):
        r = json.loads(line)
        if any(x in r["rid"] for x in EXCLUDE):
            continue
        if r["phase"] == "decode":
            RECORDED[r["rid"]] = RECORDED.get(r["rid"], 0) + r["expert_loads"]
        evs = []
        for rt in r["routes"]:
            T, EE = rt["logits_shape"]
            off = rt["logits_offset"] // 4
            evs.append((rt["layer_id"], rt["topk_ids"], raw[off:off + T * EE].reshape(T, EE)))
        by_rid[r["rid"]].append((r["phase"], bool(r.get("fused_pairs")), evs))
    return by_rid


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def alpha_swap(ids, lg, resident, alpha):
    """Replicates executor.boundary_swap (all rows). Returns new id rows and swap list."""
    sc = softmax(lg.astype(np.float64))
    order = np.argsort(-lg, axis=-1, kind="stable")
    hi, lo = 1.0 + alpha, 1.0 - alpha
    new, swaps = [], []
    for t, row in enumerate(ids):
        native = [e for e in row if 0 <= e < E]
        thr = sc[t, order[t, TOPK]]
        low = [e for e in native if e not in resident and sc[t, e] < hi * thr]
        cand = [e for e in resident if e not in native and sc[t, e] >= lo * thr]
        n = min(len(low), len(cand))
        if n == 0:
            new.append(list(native)); continue
        low_s = sorted(low, key=lambda e: sc[t, e])
        cand_s = sorted(cand, key=lambda e: lg[t, e], reverse=True)
        m = dict(zip(low_s[:n], cand_s[:n]))
        swaps += [(t, e, c) for e, c in m.items()]
        new.append([m.get(e, e) for e in native])
    return new, swaps, sc


def mass(sc, rows):
    return np.array([sc[t, r].sum() for t, r in enumerate(rows)])


def run(by_rid, K, alpha, undo):
    st = defaultdict(float)
    for rid, steps in by_rid.items():
        res = [dict() for _ in range(LAYERS)]  # expert -> last use tick
        tick = 0
        for phase, fused, evs in steps:
            for layer, ids, lg in evs:
                r = res[layer]
                rows = [[e for e in row if 0 <= e < E] for row in ids]
                decode = phase == "decode" and len(rows) in (BLOCK, 2 * BLOCK)
                if decode and alpha is not None:
                    resident = set(r)
                    new, swaps, sc = alpha_swap(ids, lg, resident, alpha)
                    union = {e for row in new for e in row}
                    useless = [(t, e, c) for t, e, c in swaps if e in union]
                    if undo and useless:
                        for t, e, c in useless:
                            new[t] = [e if x == c else x for x in new[t]]
                        union = {e for row in new for e in row}
                    nat_mass = mass(sc, rows)
                    tag = "T8" if len(rows) == 2 * BLOCK else "T4"
                    for k in ("all", tag):
                        st[f"{k}:events"] += 1
                        st[f"{k}:swaps"] += len(swaps)
                        st[f"{k}:useless"] += len(useless)
                        st[f"{k}:useless_mass"] += sum(sc[t, e] - sc[t, c] for t, e, c in useless)
                        st[f"{k}:swap_mass"] += sum(sc[t, e] - sc[t, c] for t, e, c in swaps)
                        st[f"{k}:rel_loss"] += float(((nat_mass - mass(sc, new)) / nat_mass).mean())
                        st[f"{k}:rows_changed"] += sum(1 for a, b in zip(rows, new) if set(a) != set(b))
                        st[f"{k}:rows"] += len(rows)
                    rows = new
                demand = sorted({e for row in rows for e in row})
                if decode:
                    tag = "T8" if len(rows) == 2 * BLOCK else "T4"
                    for k in ("all", tag):
                        st[f"{k}:union"] += len(demand)
                        st[f"{k}:layer_fwds"] += 1
                ordered = [e for e in demand if e in r] + [e for e in demand if e not in r]
                nwaves = 0
                for s in range(0, max(len(ordered), 1), K):
                    group = ordered[s:s + K]
                    nwaves += 1
                    for e in group:
                        if e in r:
                            tick += 1; r[e] = tick
                    for e in group:
                        if e not in r:
                            if len(r) >= K:
                                del r[min(r, key=r.get)]
                            tick += 1; r[e] = tick
                            st[f"{phase}:loads"] += 1
                            if decode:
                                st[f"{'T8' if len(rows) == 8 else 'T4'}:loads"] += 1
                if decode and nwaves > 1:
                    st["multiwave_layers"] += 1
    return st


def main():
    by_rid = load()
    out = {"requests": sorted(by_rid), "recorded_decode_loads_64": sum(RECORDED.values())}
    print("requests", len(by_rid), "recorded decode loads", out["recorded_decode_loads_64"], flush=True)
    import os
    for K in [int(k) for k in os.environ.get("SLOTS", "64,32").split(",")]:
        nat = run(by_rid, K, None, False)
        out[f"K{K}/native"] = {"decode_loads": nat["decode:loads"], "union": nat["all:union"] / nat["all:layer_fwds"],
                               "multiwave_layers": nat["multiwave_layers"]}
        for a in (0.30, 0.42, 0.60):
            for undo in (False, True):
                s = run(by_rid, K, a, undo)
                row = {"decode_loads": s["decode:loads"], "multiwave_layers": s["multiwave_layers"],
                       "union": round(s["all:union"] / s["all:layer_fwds"], 2)}
                for k in ("all", "T4", "T8"):
                    sw = s[f"{k}:swaps"]
                    row[k] = {"swaps": int(sw), "useless": int(s[f"{k}:useless"]),
                              "useless_frac": round(s[f"{k}:useless"] / sw, 4) if sw else None,
                              "useless_mass_frac": round(s[f"{k}:useless_mass"] / s[f"{k}:swap_mass"], 4) if sw else None,
                              "mean_rel_loss": round(s[f"{k}:rel_loss"] / s[f"{k}:events"], 5),
                              "rows_changed_frac": round(s[f"{k}:rows_changed"] / s[f"{k}:rows"], 4),
                              "loads": int(s[f"{k}:loads"])}
                out[f"K{K}/alpha{a:.2f}{'+undo' if undo else ''}"] = row
                print(K, a, undo, json.dumps(row), flush=True)
    print(json.dumps({k: v for k, v in out.items() if "native" in k}))
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

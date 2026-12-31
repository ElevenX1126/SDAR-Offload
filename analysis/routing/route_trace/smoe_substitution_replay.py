"""Offline replay: SMoE-style cache-aware substitution on the b (draft) positions.

Reads the fused b4 0.80 route trace (artifacts/execution/20261130/sdar-b4-route-trace/fused)
and replays the per-layer 64-slot LRU expert cache with two policies:

  exact    every miss is loaded (baseline; reproduces the 62,012 decode loads)
  sub-b    b-position-only misses are substituted (NOT loaded); a/denoise/prefill
           misses are still loaded.

A fused forward has 8 positions (topk_ids has 8 rows):
  a = rows 0..3  -> the block being committed (exact)
  b = rows 4..7  -> the next block being prefilled (draft)

The wave plan reproduces the real executor: for each layer-event, the demand set
is sorted by expert id, resident experts go first, then non-resident, chunked
into SLOTS; a miss evicts the LRU victim and loads.  A b-only expert that misses
is instead substituted and does not page in.  Rank is the column index within a
row (0 = rank 1), a proxy for router importance (topk_ids is score-descending).
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

LAYERS = 48
BLOCK = 4
SLOTS = 64


class LRU:
    def __init__(self):
        self.t = 0
        self.last = {}

    def hit(self, e):
        self.t += 1
        self.last[e] = self.t

    def victim(self, resident):
        return min(resident, key=lambda e: self.last.get(e, -1))


def load_trace(path):
    by_rid = defaultdict(list)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            by_rid[r["rid"]].append(r)
    return by_rid


def simulate(by_rid, substitute_b, min_rank=1):
    """Returns (total_loads, decode_loads, b_sub_rank_hist, b_miss_total, b_hit_total).

    When substitute_b, a b-only miss is substituted only if its best rank
    (smallest column index across the b rows) is >= min_rank; otherwise it is
    loaded exactly.
    """
    total_loads = 0
    decode_loads = 0
    b_sub = Counter()
    b_miss_total = 0
    b_hit_total = 0

    for rid, rows in by_rid.items():
        resident = [set(range(128, 128 + SLOTS)) for _ in range(LAYERS)]
        states = [LRU() for _ in range(LAYERS)]
        for row in rows:
            phase = row["phase"]
            fused = phase == "decode" and bool(row.get("fused_pairs"))
            for route in row["routes"]:
                l = route["layer_id"]
                tk = route["topk_ids"]
                if fused:
                    a_rows, b_rows = tk[:BLOCK], tk[BLOCK:]
                else:
                    a_rows, b_rows = tk, []
                exact = {e for r in a_rows for e in r if e >= 0}
                bset = {e for r in b_rows for e in r if e >= 0}
                b_only = bset - exact
                b_rank = {e: min(j + 1 for r in b_rows for j, x in enumerate(r) if x == e)
                          for e in b_only}

                demand = sorted(exact | bset)
                ordered = [e for e in demand if e in resident[l]]
                ordered += [e for e in demand if e not in resident[l]]
                for start in range(0, max(len(ordered), 1), SLOTS):
                    group = ordered[start : start + SLOTS]
                    for e in group:
                        if e in resident[l]:
                            states[l].hit(e)
                    for e in group:
                        if e not in resident[l]:
                            if substitute_b and e in b_only and b_rank[e] >= min_rank:
                                b_miss_total += 1
                                b_sub[b_rank[e]] += 1
                            else:
                                v = states[l].victim(resident[l])
                                resident[l].remove(v)
                                resident[l].add(e)
                                states[l].hit(e)
                                total_loads += 1
                                if phase == "decode":
                                    decode_loads += 1
                                if e in b_only:
                                    b_miss_total += 1
                b_hit_total += sum(1 for e in b_only if e in resident[l])
    return total_loads, decode_loads, b_sub, b_miss_total, b_hit_total


def main():
    root = Path(__file__).resolve().parent
    by_rid = load_trace(root / "fused" / "steps.jsonl")

    base_tot, base_dec, _, _, _ = simulate(by_rid, substitute_b=False)
    print("=== b-position (draft) substitution replay, 64 slots, 3 requests ===")
    print(f"baseline (all exact) : total = {base_tot}  decode = {base_dec}")
    print()

    print("=== load reduction by substitution rank threshold ===")
    print(f"{'min_rank':>9} {'decode loads':>13} {'reduction':>11}")
    print("-" * 36)
    for mr in (1, 4, 5, 6, 7, 8):
        _, dec, _, _, _ = simulate(by_rid, substitute_b=True, min_rank=mr)
        red = base_dec - dec
        print(f"{'all' if mr == 1 else f'>= {mr}':>9} {dec:>13} {red:>9} ({100*red/base_dec:.1f}%)")

    print()
    print("=== rank distribution of substituted b-only misses (rank 1 = top expert) ===")
    _, _, sub_hist, _, _ = simulate(by_rid, substitute_b=True, min_rank=1)
    tot = sum(sub_hist.values())
    for rk in range(1, 9):
        c = sub_hist.get(rk, 0)
        print(f"  rank {rk}: {c:6d}  ({c/tot*100:5.1f}%)")
    cheap = sum(sub_hist.get(r, 0) for r in (6, 7, 8))
    expensive = sum(sub_hist.get(r, 0) for r in (1, 2, 3))
    print(f"  -- rank 6-8 (cheap, near boundary) : {cheap:6d} ({cheap/tot*100:5.1f}%)")
    print(f"  -- rank 1-3 (expensive)            : {expensive:6d} ({expensive/tot*100:5.1f}%)")


if __name__ == "__main__":
    main()

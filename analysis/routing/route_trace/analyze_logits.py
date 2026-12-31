"""Offline analysis of the router logits: rank-k margin + boundary_swap feasibility.

Reads the route trace (steps.jsonl) and the sibling logits file
(``steps.jsonl.logits.bin``, raw fp32 [T, E] per route, offsets in each route), then:

  1. reports the rank-k margin (8th vs 9th logit) distribution -- the key
     property that makes edgemoe's substitution "cheap";
  2. for the b positions (draft rows 4..7 of every fused forward), replays the
     frozen edgemoe ``boundary_swap`` (alpha=0.42) and reports how many missing
     experts are substitutable, at which rank, and what softmax weight they carry.

Run:  python3 analyze_logits.py <trace_dir>
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

BLOCK = 4
TOP_K = 8
ALPHA = 0.42
HI = 1.0 + ALPHA   # 1.42
LO = 1.0 - ALPHA   # 0.58


def load(trace_dir):
    steps = []
    with open(trace_dir / "steps.jsonl") as f:
        for line in f:
            steps.append(json.loads(line))
    return steps


def read_logits(bin_path, route):
    """Read one route's [T, E] fp32 logits from the raw binary file."""
    shape = route["logits_shape"]
    n = shape[0] * shape[1]
    with open(bin_path, "rb") as f:
        f.seek(route["logits_offset"])
        return np.frombuffer(f.read(n * 4), dtype=np.float32).reshape(shape)


def softmax(x):
    x = x.astype(np.float32)
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir", type=Path)
    args = ap.parse_args()
    steps = load(args.trace_dir)
    bin_path = args.trace_dir / "steps.jsonl.logits.bin"

    margins = []          # rank-k margin per token (all phases)
    b_missing = 0         # b-position missing top-8 experts (would load)
    b_substitutable = 0   # of those, score < HI * 9th (near boundary)
    b_candidate_ok = 0    # of substitutable, a resident cand exists (>= LO * 9th)
    b_sub_rank = Counter()
    b_weight_total = 0.0
    b_weight_sub = 0.0

    for row in steps:
        fused = row["phase"] == "decode" and bool(row.get("fused_pairs"))
        for route in row["routes"]:
            lg = read_logits(bin_path, route).astype(np.float32)  # [T, E]
            topk = route["topk_ids"]                    # [T, 8]
            resident = {pair[0] for pair in route["resident_before"]}
            T, E = lg.shape
            order = np.argsort(-lg, axis=-1, kind="stable")  # desc, ties -> smaller id

            # rank-k margin for every token
            for t in range(T):
                margins.append(lg[t, order[t, TOP_K - 1]] - lg[t, order[t, TOP_K]])

            if not fused:
                continue
            # a positions (0..3) are committed -> their experts load exactly, so they
            # are never substitutable.  Only b-only missing experts (in b, not in a,
            # not resident) are substitution candidates.
            a_set = {e for t in range(BLOCK) for e in topk[t] if e >= 0}
            for t in range(BLOCK, T):
                s = softmax(lg[t])
                ninth = s[order[t, TOP_K]]             # 9th expert's softmax score
                native = {e for e in topk[t] if e >= 0}
                for e in (native - resident) - a_set:  # b-only missing -> would load
                    b_missing += 1
                    w = s[e]
                    b_weight_total += w
                    if w < HI * ninth:                 # substitutable (near boundary)
                        b_substitutable += 1
                        rank = topk[t].index(e) + 1
                        b_sub_rank[rank] += 1
                        b_weight_sub += w
                        cands = [
                            r for r in range(E)
                            if r in resident and r not in native and s[r] >= LO * ninth
                        ]
                        if cands:
                            b_candidate_ok += 1

    margins = np.array(margins)
    print("=== rank-k margin (8th vs 9th logit), all tokens ===")
    print(f"  n={len(margins)}  mean={margins.mean():.4f}  p50={np.median(margins):.4f}  "
          f"p90={np.percentile(margins, 90):.4f}  max={margins.max():.4f}")
    print(f"  share with margin < 0.03: {(margins < 0.03).mean()*100:.1f}%")
    print()
    print("=== b-position boundary_swap feasibility (alpha=0.42) ===")
    print(f"  b missing top-8 experts (would load): {b_missing}")
    print(f"  substitutable (score < 1.42*9th)   : {b_substitutable} "
          f"({100*b_substitutable/max(b_missing,1):.1f}%)")
    print(f"  substitutable AND has resident cand: {b_candidate_ok} "
          f"({100*b_candidate_ok/max(b_substitutable,1):.1f}%)")
    print(f"  weight share of substitutable      : "
          f"{100*b_weight_sub/max(b_weight_total,1e-9):.1f}%")
    print()
    print("  rank distribution of substitutable b-misses:")
    tot = sum(b_sub_rank.values())
    for rk in range(1, 9):
        c = b_sub_rank.get(rk, 0)
        print(f"    rank {rk}: {c:6d} ({c/max(tot,1)*100:5.1f}%)")


if __name__ == "__main__":
    main()

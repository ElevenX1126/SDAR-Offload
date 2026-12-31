"""Offline replay: replacement policies + per-layer capacity allocation.

Replays the fused (sdar_fused_commit=true) b4 0.80 route trace from scratch
(empty resident -> prefill -> decode) so every per-layer slot count is honored.
Policies: LRU (baseline), LFU, LRU-2, Decayed-LFU, Belady (offline OPT).
"""

import json
from collections import defaultdict, deque
from pathlib import Path

LAYERS = 48


# ---- policy state ----------------------------------------------------------

class LRU:
    def __init__(self):
        self.t = 0
        self.last = {}

    def hit(self, e):
        self.t += 1
        self.last[e] = self.t

    def victim(self, resident):
        return min(resident, key=lambda e: self.last.get(e, -1))


class LFU:
    def __init__(self):
        self.t = 0
        self.freq = defaultdict(int)
        self.last = {}

    def hit(self, e):
        self.t += 1
        self.freq[e] += 1
        self.last[e] = self.t

    def victim(self, resident):
        return min(resident, key=lambda e: (self.freq.get(e, 0), self.last.get(e, -1)))


class LRU2:
    def __init__(self):
        self.t = 0
        self.last = {}
        self.prev = {}

    def hit(self, e):
        self.t += 1
        if e in self.last:
            self.prev[e] = self.last[e]
        self.last[e] = self.t

    def victim(self, resident):
        return min(resident, key=lambda e: self.prev.get(e, -1))


class DecayedLFU:
    def __init__(self, decay):
        self.decay = decay
        self.freq = defaultdict(float)

    def hit(self, e):
        self.freq[e] = self.freq[e] * self.decay + 1.0

    def victim(self, resident):
        return min(resident, key=lambda e: self.freq.get(e, 0.0))


class Belady:
    def __init__(self, next_use):
        self.next_use = next_use  # dict expert -> deque of future event indices

    def hit(self, e):
        self.next_use[e].popleft()

    def victim(self, resident):
        return max(resident, key=lambda e: self.next_use[e][0] if self.next_use[e] else 10**9)


# ---- trace loading ---------------------------------------------------------

def load_trace(path):
    """rid -> ordered list of rows (prefill then decode)."""
    by_rid = defaultdict(list)
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            by_rid[r["rid"]].append(r)
    return by_rid


def distinct_of(route):
    return sorted({e for row in route["topk_ids"] for e in row if e >= 0})


def demand_sequence(rows):
    """per-layer list of (phase, distinct-set) in order."""
    seq = [[] for _ in range(LAYERS)]
    for row in rows:
        for route in row["routes"]:
            seq[route["layer_id"]].append((row["phase"], distinct_of(route)))
    return seq


def simulate(seq, slots, factory, phase_filter=None):
    """Replay one request. Returns loads counted for phase_filter (None=all)."""
    resident = [set(range(128, 128 + slots)) for _ in range(LAYERS)]
    states = [factory(l) for l in range(LAYERS)]
    loads = 0
    for l in range(LAYERS):
        for phase, distinct in seq[l]:
            ordered = [e for e in distinct if e in resident[l]]
            ordered += [e for e in distinct if e not in resident[l]]
            for start in range(0, max(len(ordered), 1), slots):
                group = ordered[start:start + slots]
                for e in group:
                    if e in resident[l]:
                        states[l].hit(e)
                for e in group:
                    if e not in resident[l]:
                        victim = states[l].victim(resident[l])
                        resident[l].remove(victim)
                        resident[l].add(e)
                        states[l].hit(e)
                        if phase_filter is None or phase == phase_filter:
                            loads += 1
    return loads


def belady_next_use(seq):
    """per-layer dict expert -> deque of future demand event indices."""
    nu = [defaultdict(deque) for _ in range(LAYERS)]
    for l in range(LAYERS):
        for i, (phase, distinct) in enumerate(seq[l]):
            for e in distinct:
                nu[l][e].append(i)
    return nu


def main():
    root = Path(__file__).resolve().parent
    by_rid = load_trace(root / "fused" / "steps.jsonl")

    slots_list = (24, 32, 48, 64, 96, 128)
    policies = {
        "LRU": lambda l: LRU(),
        "LFU": lambda l: LFU(),
        "LRU-2": lambda l: LRU2(),
        "DecayedLFU(0.9)": lambda l: DecayedLFU(0.9),
        "DecayedLFU(0.99)": lambda l: DecayedLFU(0.99),
    }

    print("=== decode loads over 3 requests (fused), policy x per-layer slots ===")
    header = "policy".ljust(18) + "".join(f"{s:>9}" for s in slots_list)
    print(header)
    print("-" * len(header))

    totals = {}
    for name, factory in policies.items():
        totals[name] = {s: 0 for s in slots_list}
        for rid, rows in by_rid.items():
            seq = demand_sequence(rows)
            for slots in slots_list:
                totals[name][slots] += simulate(seq, slots, factory, phase_filter="decode")
        print(name.ljust(18) + "".join(f"{totals[name][s]:>9}" for s in slots_list))

    # Belady (rebuild next-use per slot run since simulate consumes the deques)
    bel = {s: 0 for s in slots_list}
    for rid, rows in by_rid.items():
        seq = demand_sequence(rows)
        for slots in slots_list:
            nu = belady_next_use(seq)
            bel[slots] += simulate(seq, slots, lambda l: Belady(nu[l]), phase_filter="decode")
    totals["Belady(OPT)"] = bel
    print("Belady(OPT)".ljust(18) + "".join(f"{bel[s]:>9}" for s in slots_list))

    print("\n=== vs LRU@64 ===")
    base = totals["LRU"][64]
    for name in totals:
        print(name.ljust(18) + "".join(f"{totals[name][s]/base:>9.2f}" for s in slots_list))

    # ---- per-layer capacity allocation (Q3) -------------------------------
    print("\n=== per-layer capacity allocation (Q3, LRU, budget=48*64=3072) ===")
    per_layer = {l: {s: 0 for s in slots_list} for l in range(LAYERS)}
    for rid, rows in by_rid.items():
        seq = demand_sequence(rows)
        for slots in slots_list:
            resident = [set(range(128, 128 + slots)) for _ in range(LAYERS)]
            states = [LRU() for _ in range(LAYERS)]
            for l in range(LAYERS):
                for phase, distinct in seq[l]:
                    ordered = [e for e in distinct if e in resident[l]]
                    ordered += [e for e in distinct if e not in resident[l]]
                    for start in range(0, max(len(ordered), 1), slots):
                        group = ordered[start:start + slots]
                        for e in group:
                            if e in resident[l]:
                                states[l].hit(e)
                        for e in group:
                            if e not in resident[l]:
                                v = states[l].victim(resident[l])
                                resident[l].remove(v)
                                resident[l].add(e)
                                states[l].hit(e)
                                if phase == "decode":
                                    per_layer[l][slots] += 1

    uniform_64 = sum(per_layer[l][64] for l in range(LAYERS))
    print(f"uniform 64 slots/layer -> decode loads = {uniform_64}")

    cap_choices = sorted(slots_list)
    budget = LAYERS * 64

    def dp_allocate(costs):
        states = {0: (0, ())}
        for l in range(LAYERS):
            updated = {}
            remaining = LAYERS - l - 1
            for used, (cost, assignment) in states.items():
                for s in cap_choices:
                    nu = used + s
                    rem = budget - nu
                    if not (remaining * cap_choices[0] <= rem <= remaining * cap_choices[-1]):
                        continue
                    nc = cost + costs[l][s]
                    if nu not in updated or nc < updated[nu][0]:
                        updated[nu] = (nc, assignment + (s,))
            states = updated
        return states[budget]

    costs = {l: {s: per_layer[l][s] for s in cap_choices} for l in range(LAYERS)}
    opt_cost, opt_assign = dp_allocate(costs)
    print(f"optimal static allocation -> loads = {opt_cost}  saving = {uniform_64-opt_cost} ({100*(uniform_64-opt_cost)/uniform_64:.1f}%)")
    print(f"  assignment: {opt_assign}")

    print("\nper-request optimal (dynamic upper bound):")
    for rid, rows in by_rid.items():
        seq = demand_sequence(rows)
        pl = {l: {s: 0 for s in slots_list} for l in range(LAYERS)}
        for slots in slots_list:
            resident = [set(range(128, 128 + slots)) for _ in range(LAYERS)]
            states = [LRU() for _ in range(LAYERS)]
            for l in range(LAYERS):
                for phase, distinct in seq[l]:
                    ordered = [e for e in distinct if e in resident[l]]
                    ordered += [e for e in distinct if e not in resident[l]]
                    for start in range(0, max(len(ordered), 1), slots):
                        group = ordered[start:start + slots]
                        for e in group:
                            if e in resident[l]:
                                states[l].hit(e)
                        for e in group:
                            if e not in resident[l]:
                                v = states[l].victim(resident[l])
                                resident[l].remove(v)
                                resident[l].add(e)
                                states[l].hit(e)
                                if phase == "decode":
                                    pl[l][slots] += 1
        uni = sum(pl[l][64] for l in range(LAYERS))
        c = {l: {s: pl[l][s] for s in cap_choices} for l in range(LAYERS)}
        oc, oa = dp_allocate(c)
        print(f"  {rid}: uniform64={uni}  optimal={oc}  saving={uni-oc} ({100*(uni-oc)/uni:.1f}%)")


if __name__ == "__main__":
    main()

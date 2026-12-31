"""Analyze the b4 route trace and build the data for the trace heatmap."""

import argparse
import base64
import json
from collections import Counter, defaultdict, deque, OrderedDict
from dataclasses import dataclass
from pathlib import Path


LAYERS = 48
EXPERTS = 128
BLOCK = 4


@dataclass
class Event:
    raw: dict
    kind: str
    block: int
    iteration: int

    @property
    def routes(self):
        return self.raw['routes']


def read_variant(path):
    requests = json.loads((path / 'requests.json').read_text())['requests']
    by_rid = defaultdict(list)
    with (path / 'steps.jsonl').open() as trace:
        for line in trace:
            row = json.loads(line)
            assert [r['layer_id'] for r in row['routes']] == list(range(LAYERS))
            by_rid[row['rid']].append(row)
    assert len(requests) == 3 and set(by_rid) == {r['rid'] for r in requests}
    for request in requests:
        block = iteration = 0
        previous_masks = 0
        events = []
        for row in by_rid[request['rid']]:
            masks = row['remaining_masks']
            if row['phase'] == 'prefill':
                kind = 'prefill'
            elif row['fused_pairs']:
                assert masks == [[BLOCK]]
                block += 1
                iteration = 1
                kind = 'fused'
            elif masks == [[0]] or not masks:
                assert path.name == 'unfused' and iteration
                kind = 'commit'
            else:
                assert len(masks) == len(masks[0]) == 1, masks
                if previous_masks == 0 or masks[0][0] >= previous_masks:
                    block += 1
                    iteration = 1
                else:
                    iteration += 1
                kind = 'denoise'
            events.append(Event(row, kind, block, iteration))
            if row['phase'] == 'decode':
                previous_masks = 0 if kind == 'commit' else masks[0][0]
        yield request, events


def ids(rows):
    return {e for row in rows for e in row if e >= 0}


def replay_wave_plan(resident, distinct, slots):
    ordered = [e for e in distinct if e in resident]
    ordered.extend(e for e in distinct if e not in resident)
    waves = []
    for start in range(0, max(len(ordered), 1), slots):
        group = ordered[start:start + slots]
        for expert in group:
            if expert in resident:
                resident.move_to_end(expert)
        loads = []
        for expert in group:
            if expert not in resident:
                _, slot = resident.popitem(last=False)
                resident[expert] = slot
                loads.append([expert, slot])
        waves.append({'experts': group, 'slots': [resident[e] for e in group], 'loads': loads})
    return waves


def load_count(waves):
    return sum(len(w['loads']) for w in waves)


def prioritize_b(resident, b_experts):
    for expert in list(resident):
        if expert in b_experts:
            resident.move_to_end(expert)


def replay(events, slots, policy='lru', verify=False):
    residency = [OrderedDict((EXPERTS + i, i) for i in range(slots)) for _ in range(LAYERS)]
    stats = defaultdict(Counter)
    for event in events:
        for route in event.routes:
            resident = residency[route['layer_id']]
            distinct = sorted(ids(route['topk_ids']))
            if verify:
                assert distinct == route['distinct']
                assert list(resident.items()) == [tuple(x) for x in route['resident_before']]
            waves = replay_wave_plan(resident, distinct, slots)
            if verify:
                assert waves == route['waves']
                assert list(resident.items()) == [tuple(x) for x in route['resident_after']]
            if policy == 'b-priority' and event.kind == 'fused':
                prioritize_b(resident, ids(route['topk_ids'][BLOCK:]))
            counts = stats[event.raw['phase']]
            counts['loads'] += load_count(waves)
            counts['requests'] += len(distinct)
            counts['multiwave'] += len(waves) > 1
            counts['layers'] += 1
    return {phase: dict(numbers) for phase, numbers in stats.items()}


def fused_detail(events):
    result = Counter()
    for index, event in enumerate(events):
        if event.kind != 'fused':
            continue
        following = []
        for step in events[index + 1:]:
            if step.block != event.block:
                break
            following.append(step)
        result['fused_blocks'] += 1
        result[f'follow_{len(following)}'] += 1
        for layer, route in enumerate(event.routes):
            a_experts = ids(route['topk_ids'][:BLOCK])
            b_experts = ids(route['topk_ids'][BLOCK:])
            result.update(a=len(a_experts), b=len(b_experts), intersection=len(a_experts & b_experts),
                          union=len(a_experts | b_experts), layers=1)
            before = OrderedDict(route['resident_before'])
            joined = before.copy()
            split = before.copy()
            prioritized = before.copy()
            joint = load_count(replay_wave_plan(joined, sorted(a_experts | b_experts), 64))
            a_loads = load_count(replay_wave_plan(split, sorted(a_experts), 64))
            b_loads = load_count(replay_wave_plan(split, sorted(b_experts), 64))
            result.update(joined=joint, split=a_loads + b_loads)
            replay_wave_plan(prioritized, sorted(a_experts | b_experts), 64)
            prioritize_b(prioritized, b_experts)
            for offset, step in enumerate(following):
                demand = step.routes[layer]['distinct']
                counts = [load_count(replay_wave_plan(state, demand, 64))
                          for state in (joined, split, prioritized)]
                result.update(later_joined=counts[0], later_split=counts[1], later_prioritized=counts[2])
                result['later_layer_events'] += 1
                result['later_split_differences'] += counts[0] != counts[1]
                result['later_priority_differences'] += counts[0] != counts[2]
                if offset == 0:
                    result.update(next_joined=counts[0], next_split=counts[1], next_prioritized=counts[2])
    return result


def locality(events):
    result = defaultdict(Counter)
    recent = [set() for _ in range(LAYERS)]
    frequency = [Counter() for _ in range(LAYERS)]
    previous = None
    previous_b = None
    for event in events:
        if event.kind == 'prefill':
            continue
        current_b = []
        for layer, route in enumerate(event.routes):
            before = {expert for expert, _ in route['resident_before']}
            demand = set(route['distinct'])
            misses = demand - before
            assert misses == {expert for w in route['waves'] for expert, _ in w['loads']}
            b = ids(route['topk_ids'][BLOCK:]) if event.kind == 'fused' else demand
            current_b.append(b)
            if previous is not None:
                stats = result['same_block' if event.block == previous.block else 'cross_block']
                assert event.kind != 'commit'
                stats.update(pairs=1, intersection=len(b & previous_b[layer]), union=len(b | previous_b[layer]),
                             b_total=len(b), b_misses=len(b - before))
            if previous is not None:
                baseline = result['causal_last_layer_event']
                candidates = recent[layer] - before
                baseline.update(issued=len(candidates), covered=len(candidates & misses), misses=len(misses))
                for budget in (1, 2, 4):
                    candidates = set(sorted(frequency[layer].keys() - before,
                                            key=lambda e: (-frequency[layer][e], e))[:budget])
                    result[f'causal_hot_{budget}'].update(issued=len(candidates), covered=len(candidates & misses), misses=len(misses))
            recent[layer] = demand
            frequency[layer].update(demand)
        previous, previous_b = event, current_b
    return result


def rows_summary(events):
    result = defaultdict(Counter)
    for event in events:
        phase = event.raw['phase']
        for category in {phase, event.kind}:
            result[category].update(forwards=1)
            for field in ('seconds', 'page_in_seconds', 'wave_execution_seconds', 'expert_loads',
                          'expert_requests', 'process_read_bytes', 'device_read_bytes', 'multiwave_layers'):
                result[category][field] += event.raw[field]
    return result


def oracle_decode_loads(events, slots):
    """Farthest-next-use eviction with a whole one-wave demand set pinned."""
    decode = [e for e in events if e.raw['phase'] == 'decode']
    loads = 0
    for layer in range(LAYERS):
        routes = [event.routes[layer] for event in decode]
        resident = {expert for expert, _ in routes[0]['resident_before']}
        next_uses = defaultdict(deque)
        for index, route in enumerate(routes):
            for expert in route['distinct']:
                next_uses[expert].append(index)
        for route in routes:
            demand = set(route['distinct'])
            assert len(demand) <= slots
            for expert in demand:
                next_uses[expert].popleft()
            incoming = demand - resident
            eviction_candidates = sorted(
                resident - demand,
                key=lambda expert: (next_uses[expert][0] if next_uses[expert] else len(routes), expert),
                reverse=True,
            )
            resident.difference_update(eviction_candidates[:len(incoming)])
            resident.update(incoming)
            loads += len(incoming)
    return loads


def per_layer_loads(events, capacities):
    demands_by_layer = [[] for _ in range(LAYERS)]
    for event in events:
        for route in event.routes:
            demands_by_layer[route['layer_id']].append((event.raw['phase'], route['distinct']))
    profiles = []
    for demands in demands_by_layer:
        loads_by_size = {}
        for slots in capacities:
            resident = OrderedDict((EXPERTS + i, i) for i in range(slots))
            loads = 0
            for phase, distinct in demands:
                waves = replay_wave_plan(resident, distinct, slots)
                if phase == 'decode':
                    loads += load_count(waves)
            loads_by_size[slots] = loads
        profiles.append(loads_by_size)
    return profiles


def fit_layer_capacities(training_profiles):
    capacities = sorted(training_profiles[0][0])
    budget = LAYERS * 64
    states = {0: (0, ())}
    for layer in range(LAYERS):
        costs = {k: sum(profile[layer][k] for profile in training_profiles) for k in capacities}
        updated = {}
        remaining = LAYERS - layer - 1
        for used, (cost, assignment) in states.items():
            for slots in capacities:
                new_used = used + slots
                remaining_budget = budget - new_used
                if not remaining * capacities[0] <= remaining_budget <= remaining * capacities[-1]:
                    continue
                new_cost = cost + costs[slots]
                if new_used not in updated or new_cost < updated[new_used][0]:
                    updated[new_used] = new_cost, (*assignment, slots)
        states = updated
    return states[budget][1]


def encode_grid(events, kind):
    values = ((load_count(r['waves']) if kind == 'loads' else len(r['distinct']))
              for event in events for r in event.routes)
    return base64.b64encode(bytes(values)).decode('ascii')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace_root', type=Path)
    parser.add_argument('--template', type=Path)
    parser.add_argument('--visual', type=Path)
    args = parser.parse_args()
    report = {}
    visual = {}
    outputs = {}
    for variant in ('fused', 'unfused'):
        variant_report = {}
        variant_visual = {}
        totals = defaultdict(Counter)
        traces = list(read_variant(args.trace_root / variant))
        layer_loads = Counter()
        profiles = {}
        for request, events in traces:
            item = request['item_id']
            outputs.setdefault(item, {})[variant] = request['output_ids']
            denominators = rows_summary(events)
            for key, value in denominators.items():
                totals[key].update(value)
            assert replay(events, 64, verify=True)['decode']['loads'] == denominators['decode']['expert_loads']
            sweeps = {}
            for slots in (24, 32, 48, 64, 96, 128):
                for policy in ('lru', 'b-priority') if variant == 'fused' else ('lru',):
                    for phase, counts in replay(events, slots, policy).items():
                        case = f'{policy}_{slots}_{phase}'
                        totals[case].update(counts)
                        if phase == 'decode':
                            sweeps[case] = counts
            if variant == 'fused':
                details = fused_detail(events)
                totals['fused_detail'].update(details)
                for key, value in locality(events).items():
                    totals[key].update(value)
                profiles[item] = per_layer_loads(events, range(48, 97, 8))
            decode = [e for e in events if e.raw['phase'] == 'decode']
            for event in decode:
                for route in event.routes:
                    layer_loads[route['layer_id']] += load_count(route['waves'])
            variant_report[item] = dict(tokens=len(request['output_ids']), wall=request['wall_seconds'],
                                        finish=request['finish_reason'], sweep=sweeps,
                                        oracle_64_loads=oracle_decode_loads(events, 64), **denominators)
            variant_visual[item] = dict(
                tokens=len(request['output_ids']), loads=encode_grid(decode, 'loads'),
                requests=encode_grid(decode, 'requests'),
                forwards=[[e.kind, e.block, e.iteration,
                           e.raw['remaining_masks'][0][0] if e.raw['remaining_masks'] else None,
                           e.raw['expert_loads'], e.raw['expert_requests']] for e in decode],
            )
        for item, profile in profiles.items():
            assignment = fit_layer_capacities([p for name, p in profiles.items() if name != item])
            variant_report[item]['held_out_layer_allocation'] = dict(
                loads=sum(cost[slots] for cost, slots in zip(profile, assignment)),
                slots=list(assignment),
            )
        totals['layer_loads'] = dict(sorted(layer_loads.items()))
        report[variant] = {'items': variant_report, 'totals': totals}
        visual[variant] = variant_visual
    for item, pair in outputs.items():
        a, b = pair['fused'], pair['unfused']
        prefix = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        report.setdefault('token_alignment', {})[item] = dict(common_prefix=prefix, identical=a == b)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.visual:
        assert args.template
        template = args.template.read_text()
        assert template.count('__TRACE_DATA__') == 1
        payload = json.dumps(visual, ensure_ascii=False, separators=(',', ':')).replace('<', r'\u003c')
        args.visual.write_text(template.replace('__TRACE_DATA__', payload))


if __name__ == '__main__':
    main()

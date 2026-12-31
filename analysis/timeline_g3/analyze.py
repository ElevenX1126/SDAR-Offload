"""Compute G3 bandwidth and gap estimates from the retained, de-identified samples."""
from pathlib import Path
import json, csv
from statistics import mean
ROOT = Path(__file__).resolve().parent
D = ROOT / 'data'
# Decimal GB/s for the unified memory spec. GiB/s for the same-drive short run.
EXPERT = 9 * 2**20
GPU = 273e6   # bytes per ms
SSD = 6.30 * 2**30 / 1000
DENSE = 2 * (48 * (5120 * 2048 + 2048 * 4096 + 128 * 2048) + 151936 * 2048)


def group(arm, t=0):
    src = D / ('ns-ar-retry' if arm=='ar' else 'ns-s2-g3')
    steps = json.loads(Path(str(src)+'-coverage.json').read_text())
    with src.with_suffix('.csv').open(encoding='utf-8-sig') as f:
        layers = list(csv.DictReader(f))
    if t:
        steps = [s for s in steps if s['t']==t]
        layers = [r for r in layers if int(r['t'])==t]
    n = len(steps)
    assert len(layers) == 48*n
    for s in steps:
        subset = [r for r in layers if int(r['step'])==s['step']]
        assert list(range(48)) == [int(r['layer']) for r in subset]
        assert sum(int(r['loads']) for r in subset)==s['loads']
        assert abs(s['span']-sum(s[k] for k in ['io_only','gpu_only','together','neither']))<1e-5
        assert abs(s['span']-s['neither']-s['io']-s['gpu']+s['together'])<1e-5
    def avg(k): return mean(s[k] for s in steps)
    def layer_sum(k): return sum(float(r[k] or 0) for r in layers)/n
    def gain(x): return x/(avg('span')-x)*100
    mixed = [r for r in layers if r['kind']=='mixed']
    assert all(float(r['hot_tail'])==0 for r in mixed)
    # Each mixed layer overlaps resident experts with SSD, then runs missing experts.
    # Unsplit + capacity-overflow layers use serial read and compute in the model.
    needed = 0
    for r in layers:
        e, m = int(r['experts']), int(r['loads'])
        h = e-m if r['kind']=='mixed' else 0
        assert 0<=m<=e
        needed += max(h*EXPERT/GPU, m*EXPERT/SSD) + (e-h)*EXPERT/GPU
    gap = avg('neither')
    inner = layer_sum('main_gaps')/1000
    edge = layer_sum('ready_gap')/1000
    return dict(arm=arm + (f'-T{t}' if t else ''), n=n, span_ms=avg('span'),
                io_only_ms=avg('io_only'), gpu_only_ms=avg('gpu_only'), overlap_ms=avg('together'),
                uncovered_ms=gap, uncovered_pct=100*gap/avg('span'), control_ms=avg('control_no_gpu_ms'),
                after_cqe_ms=avg('after_cqe_no_gpu_ms'), loads=avg('loads'), logical_experts=layer_sum('experts'),
                io_window_ms=avg('io'), io_gib_s=avg('loads')*EXPERT*1000/(avg('io')*2**30),
                ideal_read_ms=avg('loads')*EXPERT/SSD, ideal_dense_ms=DENSE/GPU,
                ideal_path_ms=DENSE/GPU+needed/n, mixed=len(mixed), multi=sum(r['kind']=='multi' for r in layers),
                inner_gap_ms=inner, ready_gap_ms=edge, graph_gain_pct=gain(inner+edge),
                quarter_gap_gain_pct=gain(gap/4), half_gap_gain_pct=gain(gap/2), all_gap_gain_pct=gain(gap))


if __name__ == '__main__':
    rows=[group('ar'), group('s2'), group('s2',4), group('s2',8)]
    assert rows[0]['mixed']+rows[1]['mixed']==981 and sum(x['n'] for x in rows[:2])==32
    with (ROOT/'summary.csv').open('w',newline='') as f:
        out=csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        for r in rows:
            out.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in r.items()})

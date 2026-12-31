"""Recalculate paired 8-question and 80-question comparisons, preserving cohorts."""
from pathlib import Path
import csv, json, math, hashlib
from analyze import group
ROOT = Path(__file__).resolve().parent
D = ROOT / "data"
def read(name):
    return json.loads((D/name).read_text())
def csvrows(name):
    with (D/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def require(expr, why):
    if not expr:
        raise ValueError(why)
def same(x,y):
    require(math.isclose(float(x),float(y),rel_tol=1e-6,abs_tol=1e-6),(x,y))
def main():
    ref=read('attest.json')['active']
    for name in ['init.py','run.sh','patch_timeline.py','patch_graph.py','patch_pairs.py','local_moe.py']:
        key=name if name!='local_moe.py' else 'overlay/sglang/srt/layers/moe/paged_experts/local_moe.py'
        require(hashlib.sha256((ROOT/'spark'/name).read_bytes()).hexdigest()==ref[key],name)
    records=[]
    def log(cohort,arm,config,tokens,fw,seconds,loads,wall=None):
        records.append(dict(cohort=cohort,model=arm,version=config,tokens=tokens,forwards=fw,
            expert_loads=loads,decode_seconds=seconds,ms_per_forward=seconds*1000/fw,decode_tps=tokens/seconds,
            wall_tps=tokens/wall if wall else ''))
    for arm in ['ar','s2']:
        trace=read("verified.json")[arm]
        require(trace['3']['logits_sha256']==trace['0']['logits_sha256'] and trace['3']['local_hot']==trace['3']['local_cold']>0,arm)
        rows=read('v2-g3-pairs.json')[arm]
        require(len(rows)==len({r['item'] for r in rows})==8,arm)
        bench=[r for r in csvrows('bench-items.csv') if r['arm']==arm]
        for r in rows:
            require(r['input_match'] and r['output_prefix'] and r['same_counts'],r['item'])
            pair=[b for b in bench if b['item']==r['item']]
            require(sorted(b['mode'] for b in pair)==list('0123'),r['item'])
            for b in pair:
                require(b['sha256']==r['digest'],r['item'])
                same(b['expert_loads'],r['old']['expert_loads'])
                same(b['fw'],r['fw'])
                if b['mode']=='3':
                    same(b['seconds'],r['g3']['seconds'])
                    same(b['local_hot'],b['local_cold'])
            for c in ['old','g3']:
                same(r[c]['pager_buffered_reads'],0)
        tokens=sum(r['tokens'] for r in rows)
        fw=sum(r['fw'] for r in rows)
        loads=sum(r['old']['expert_loads'] for r in rows)
        log('8 prefix',arm,'v2',tokens,fw,sum(r['old']['seconds'] for r in rows),loads)
        for k in ('v3','opt5a','serial','overlap'):
            b=read('system8.json')[arm]['stats'][k]['all']
            for x,y in [(b['tok'],tokens),(b['fw'],fw),(b['ld'],loads)]:same(x,y)
            log('8 system',arm,'packed' if k=='v3' else k,tokens,fw,b['sec'],loads)
        for k,b in read('breakable8.json')[arm].items():
            same(b['tok'],tokens)
            same(b['fw'],fw)
            same(b['ld'],loads)
            log('8 breakable',arm,k,tokens,fw,b['sec'],loads)
        for mode in '0123':
            part=[x for x in bench if x['mode']==mode]
            sec=sum(float(x['seconds']) for x in part)
            log('8 local',arm,'G'+mode,tokens,fw,sec,loads)
            if mode=='3':
                same(sec,sum(r['g3']['seconds'] for r in rows))
        audit=read('audit80.json')[arm]
        checks=audit['checks']
        require(all(v==0 if k.endswith('_mm') else v==80 if k in ('output_equal','input_len_equal') else v is True for k,v in checks.items()),arm)
        pairs=[x for x in csvrows('paired80.csv') if x['模型'].lower()==arm]
        require(len({x['题号'] for x in pairs})==len(pairs)==80,arm)
        for k in ['v2','G0']:
            s=audit[k]
            b=s['all']
            same(sum(float(x[k+'decode秒']) for x in pairs),b['seconds'])
            same(sum(int(x['换入数']) for x in pairs),b['expert_loads'])
            same(sum(int(x['输出token']) for x in pairs),s['tokens'])
            same(b['pager_buffered_reads'],0)
            log('80 EOS',arm,k,s['tokens'],b['fw'],b['seconds'],b['expert_loads'],s['wall_s'])
        summary=next(r for r in csvrows('../summary.csv') if r['arm']==arm)
        for k,v in group(arm).items():
            if k!='arm':same(summary[k],v)
    with (ROOT/'comparisons.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print('Paired measurements verified')
if __name__=='__main__':
    main()

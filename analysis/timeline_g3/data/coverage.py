"""Interval union on the Nsight timebase. IO uses userspace markers, not hardware busy."""
from pathlib import Path
from collections import defaultdict
import csv,json,sys,sqlite3
def merge(seq):
    seg=[]
    for a,b in sorted(seq):
        if a>=b:continue
        if seg and a<=seg[-1][1]:seg[-1]=(seg[-1][0],max(b,seg[-1][1]))
        else:seg.append((a,b))
    return seg
def dur(seq):
    return sum(b-a for a,b in merge(seq))
def clips(seq,x,y):
    return [(max(a,x),min(b,y)) for a,b in seq if b>x and a<y]
def run(name):
    assert Path(name+'.exit').read_text().strip()=='0'
    p=Path(name)
    c=sqlite3.connect('file:'+name+'.sqlite?mode=ro',uri=True)
    traces=[(a,s.split('|')[1:]) for a,s in c.execute("select start,text from NVTX_EVENTS where text like 'JOINT|%' order by start")]
    ks=[]
    for typ in ['KERNEL','MEMCPY','MEMSET']:
        table='CUPTI_ACTIVITY_KIND_'+typ
        if c.execute('pragma table_info('+table+')').fetchone():ks.extend(c.execute('select start,end from '+table))
    gpu=merge(ks)
    steps=[json.loads(l) for l in (p/'steps.jsonl').read_text().splitlines() if json.loads(l)['phase']=='decode']
    out=[]
    for stamp,tag in traces:
        if tag[0]=='FW':
            start=stamp
            i=int(tag[1])
            seq=[]
        elif tag[0]=='L':
            seq.append(dict(t=int(tag[2]),layer=int(tag[1])))
        elif tag[0]=='END':
            end=stamp
            r=steps[i-1]
            t=seq[0]['t']
            assert t==(1 if 'ns-ar' in name else 8 if r['fused_pairs'] else 4)
            assert len(seq)==48 and [d['layer'] for d in seq]==list(range(48))
            assert sum(d['loads'] for d in seq)==r['expert_loads']
            assert all(i['t']==t for i in seq)
            # Drop only leading and trailing sampler/scheduler outside the per-layer view.
            def stats(x,y):
                ios=clips([(z['ISSUE'],z['CQE']) for z in seq if z['loads']],x,y)
                gg=clips(gpu,x,y)
                both=merge(ios+gg)
                io=dur(ios);g=dur(gg);u=dur(both)
                return dict(span=y-x,io=io,gpu=g,gpu_only=u-io,io_only=u-g,together=g+io-u,neither=y-x-u)
            total=stats(start,end)
            # From layer 0 CPU observation of top-k to layer 47 CPU observation, excluding boundaries.
            inner=stats(seq[0]['CPU'],seq[-1]['CPU'])
            ready=prep=gap=0
            for d in seq[:47]:
                st=d['CPU']
                ed=d['ISSUE'] if d['loads'] else d['PLAN']
                ready+=ed-st-dur(clips(gpu,st,ed))
                if d['loads']:
                    prep+=ed-d['PLAN']-dur(clips(gpu,d['PLAN'],ed))
            # First post-completion wait on GPU, including any delayed CPU dispatch; no hardware stall attribution.
            io_layers=[d for d in seq if d['loads']]
            for d in io_layers:
                if d['layer']==47: continue
                following=next((a for a,b in gpu if b>d['CQE']),None)
                if following is not None:gap+=max(0,following-d['CQE'])
            out.append(dict(name=name,t=t,step=i,loads=r['expert_loads'],steps_seconds=r['seconds'],
                            **{k:round(v*1e-6,6) for k,v in total.items()},**{'inner_'+k:round(v*1e-6,6) for k,v in inner.items()},
                            control_no_gpu_ms=round(ready/1e6,6),prep_no_gpu_ms=round(prep/1e6,6),after_cqe_no_gpu_ms=round(gap/1e6,6)))
        elif tag[0]=='ISSUE':seq[-1].setdefault('ISSUE',stamp)
        elif tag[0]=='CQE':seq[-1]['CQE']=stamp
        elif tag[0]=='PLAN':
            seq[-1]['loads']=int(tag[3])
            seq[-1]['PLAN']=stamp
        elif tag[0]=='CPU':seq[-1]['CPU']=stamp
    assert len(out)==16
    return out
if __name__=='__main__':
    for name in sys.argv[1:]:
        records=run(name)
        Path(name,'coverage.json').write_text(json.dumps(records))
        for t in sorted(set(r['t'] for r in records)):
            a=[r for r in records if r['t']==t]
            print(name,t,{k:round(sum(r[k] for r in a)/len(a),3) for k in a[0] if k not in ('step','name','t')})

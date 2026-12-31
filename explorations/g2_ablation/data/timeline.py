"""Joint timeline based on runtime correlation, no clock alignment by wall time.
All results in microseconds. I/O denotes the userspace submit-to-CQE envelope.
"""
import sqlite3, csv, json, sys, math, statistics, bisect
from pathlib import Path
from collections import Counter,defaultdict

def unionlen(ev):
    stop=tot=0
    for a,b,*_ in sorted(ev):
        tot+=max(0,b-max(stop,a))
        stop=max(stop,b)
    return tot
def analyze(name):
    db=sqlite3.connect('file:'+name+'.sqlite?mode=ro',uri=True)
    markers=db.execute("select start,text from NVTX_EVENTS where text like 'JOINT|%' order by start").fetchall()
    grouped=[]
    for start,text in markers:
        tag,*data=text.split('|')[1:]
        if tag=='FW':
            step=int(data[0])
            startfw=start; continue
        elif tag=='L':
            l,t=map(int,data)
            m=defaultdict(list)
            grouped.append((step,l,t,startfw,m))
        elif tag=='END':continue
        else:pass
        m[tag].append([start,*map(int,data)])
    assert len(grouped)==768
    names=dict(db.execute("select id,value from StringIds"))
    stamps=dict(db.execute("select correlationId,start from CUPTI_ACTIVITY_KIND_RUNTIME"))
    ks=[(a,b,stamps[c],names[d],e,f) for a,b,c,d,e,f in db.execute("select start,end,correlationId,shortName,graphNodeId,streamId from CUPTI_ACTIVITY_KIND_KERNEL")]
    cp=[(a,b,stamps[c],d,e,f) for a,b,c,d,e,f in db.execute("select start,end,correlationId,bytes,copyKind,streamId from CUPTI_ACTIVITY_KIND_MEMCPY")]
    for seq in (ks,cp):seq.sort(key=lambda x:(x[2],x[0]))
    routers=[k for k in ks if k[3]=='_router_triton_kernel']
    assert len(routers)==len(grouped)
    kts=[x[2] for x in ks];cts=[x[2] for x in cp]
    rows=[]; events=[]
    for i,(step,l,t,f0,m) in enumerate(grouped):
        assert l==i%48
        def at(k):return m[k][0][0]
        def span(seq,times,a,b):
            return seq[bisect.bisect_left(times,a):bisect.bisect_left(times,b)]
        start=at('L');end=at('RETURN')
        plan,waves,experts,loads=m['PLAN'][0]
        r=dict(name=name,step=step,layer=l,t=t,waves=waves,experts=experts,loads=loads)
        io=m.get('ISSUE');cq=m.get('CQE')
        assert bool(io)==bool(loads)==bool(cq)
        if io:assert sum(x[1] for x in io)==sum(x[1] for x in cq)
        r['kind']='mixed' if 'COLD' in m else ('multi' if waves>1 else 'single')
        r['bin']=str(loads) if loads<3 else '3+'
        mem=span(cp,cts,start,end)
        large=[x for x in mem if x[4]==1 and x[3] in (3145728,6291456)]
        assert len(large)==loads*2,(l,t,large,loads)
        assert sum(x[3] for x in large)==loads*9437184
        # Runtime API times assign GPU work to its issuing layer even with queued kernels.
        d2h=[x for x in mem if x[4]==2 and x[2]<at('CPU')]
        assert len(d2h)==2,(l,t,d2h)
        def add(k,x):r[k]=round(x/1000,3)
        def event(track,kind,a,b):
            events.append([step,l,t,loads,track,kind,round((a-f0)/1000,3),round((b-f0)/1000,3)])
        rt=routers[i]
        event('GPU','router',rt[0],rt[1])
        for a,b,*_ in d2h:event('D2H','d2h',a,b)
        event('CPU','route',at('CPU'),at('ROUTED'))
        event('CPU','LRU',at('ROUTED'),plan)
        add('router_cpu',at('CPU')-rt[1])
        add('cpu_route',at('ROUTED')-at('CPU'))
        add('lru',plan-at('ROUTED'))
        add('d2h',unionlen(d2h))
        if io:
            event('CPU','prep',plan,at('ISSUE'))
            for a,b in zip(io,m['SUBMITTED']):event('CPU','submit',a[0],b[0])
            for c in cq:event('io_uring','CQE',c[0],c[0])
            event('io_uring','I/O',at('ISSUE'),cq[-1][0])
            for a,b,_,size,*_ in large:event('Copy','w13' if size==6291456 else 'w2',a,b)
            add('plan_issue',at('ISSUE')-plan)
            add('submit',sum(b[0]-a[0] for a,b in zip(io,m['SUBMITTED'])))
            add('io_span',cq[-1][0]-at('ISSUE'))
            add('copy_tail',max(x[1] for x in large)-cq[-1][0])
            add('copy_busy',unionlen(large))
        if waves>1:
            rows.append(r);continue
        assert 'SINGLE' in m or 'COLD' in m, m
        mix=r['kind']=='mixed'
        k0=at('COLD' if mix else 'SINGLE')
        main=span(ks,kts,k0,end)
        assert main and any(x[3]=='_moe_sum_reduce_kernel' for x in main),(step,l,t,k0,end,main)
        r['graph_nodes']=sum(bool(k[4]) for k in main)
        r['kernels']=len(main)
        first=min(x[0] for x in main);last=max(x[1] for x in main)
        for a,b,*_ in main:event('GPU','cold' if mix else 'single',a,b)
        add('main_kernel_span',last-first)
        add('main_kernel_busy',unionlen(main))
        add('main_gaps',last-first-unionlen(main))
        add('main_host',end-k0)
        if mix:
            hot=span(ks,kts,at('HOT'),k0)
            assert hot
            for a,b,*_ in hot:event('GPU','hot',a,b)
            last_hot=max(x[1] for x in hot)
            last_copy=max(x[1] for x in large)
            ready=max(last_hot,last_copy)
            add('hot_busy',unionlen(hot))
            add('hot_span',last_hot-min(x[0] for x in hot))
            add('hot_tail',max(0,last_hot-last_copy))
            add('hot_margin',last_copy-last_hot)
            add('ready_gap',first-ready)
            add('copy_gap',first-last_copy)
            add('copy_before_hot',max(0,min(x[0] for x in hot)-last_copy))
            add('cqe_lag',min(x[0] for x in large[-2:])-cq[-1][0])
            add('queue_lead',ready-min(x[2] for x in main))
            event('GPU','gap',ready,first)
        if l<47:
            add('end_next_router',routers[i+1][1]-last)
        rows.append(r)
    out=Path(name)
    with (out/'timeline.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        w.writeheader();w.writerows(rows)
    (out/'events.json').write_text(json.dumps(events,separators=(',',':')))
    return rows

if __name__=='__main__':
    for name in sys.argv[1:]:
        rows=analyze(name)
        for t in sorted(set(r['t'] for r in rows)):
            part=[r for r in rows if r['t']==t]
            mix=[r for r in part if r['kind']=='mixed']
            print(name,t,len(part),Counter(r['kind'] for r in part), Counter((r['graph_nodes'],r['kernels']) for r in part if r['kind']!='multi'))
            for k in ['router_cpu','main_gaps','ready_gap','copy_tail','queue_lead']:
                a=[r[k] for r in part if k in r]
                print(k,round(min(a),2),round(statistics.median(a),2),round(statistics.mean(a),2),round(max(a),2),sum(x<0 for x in a))

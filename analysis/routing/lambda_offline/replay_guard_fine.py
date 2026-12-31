import collections,json,pathlib,numpy as np,sys
root=pathlib.Path.home()/'sdar/runs/sdar-trace14-natural-20261204-025810/trace14'
req=json.loads((root/'requests.json').read_text())['requests']
names={x['rid']:x['item_id'] for x in req}
excluded='math_prm800k_500/168'
mode=sys.argv[1] if len(sys.argv)>1 else 'frozen'
settings=[('base_0.012',.012,None),('soft_current',.020,('tail',4,.10))]
settings.append(('relative/4/.020',.020,('relative',4,.10)))
for native_share,beta,prices in ((.20,4,(.023,.024,.025)),(.40,4,(.027,.029,.031)),(.60,4,(.030,.033,.036)),(.50,7,(.035,.037,.039))):
    settings.extend((f'guardmix/{native_share}/{beta}/{p}',p,('guardmix',beta,.10,native_share)) for p in prices)
metrics={tag:collections.defaultdict(list) for tag,_,_ in settings}
slots=32

def reset(size):
    return collections.OrderedDict((128+i,i) for i in range(size))

def advance(c, distinct, size):
    ordered=[e for e in distinct if e in c]+[e for e in distinct if e not in c]
    loads=0
    for n in range(0,len(ordered),size):
        wave=ordered[n:n+size]
        for e in wave:
            if e in c:c.move_to_end(e)
        for e in wave:
            if e not in c:
                _,slot=c.popitem(last=False)
                c[e]=slot
                loads+=1
    return loads

weights=np.memmap(root/'steps.jsonl.logits.bin',dtype=np.float32,mode='r')
current=None
stats=collections.Counter()
layer_counts=collections.Counter()
shape_counts=collections.Counter()
for line in (root/'steps.jsonl').open():
    batch=json.loads(line);rid=batch['rid']
    if rid!=current:
        c64=[reset(64) for _ in range(48)]
        c32=[reset(32) for _ in range(48)]
        if mode=='stateful':
            cp={tag:[reset(32) for _ in range(48)] for tag,_,_ in settings}
        current=rid
    take=batch['phase']=='decode' and names.get(rid) not in (None,excluded)
    count64=0
    for r in batch.get('routes',[]):
        layer=r['layer_id']; dst=r['distinct']
        stats['native64_routes']+=1
        stats['native64_before_matches']+=list(c64[layer].items())==[tuple(x) for x in r['resident_before']]
        loads=advance(c64[layer],dst,64)
        count64+=loads
        stats['native64_after_matches']+=list(c64[layer].items())==[tuple(x) for x in r['resident_after']]
        stats['native64_wave_load_matches']+=loads==sum(len(w['loads']) for w in r['waves'])
        R={i for i in c32[layer] if i<128}
        loads32=advance(c32[layer],dst,32)
        if not take:
            if mode=='stateful':
                for caches in cp.values():advance(caches[layer],dst,32)
            continue
        native=np.array(r['topk_ids'],dtype=np.int16)
        T,K=native.shape
        assert T in (4,8) and K==8 and (native>=0).all() and (native<128).all()
        assert r['logits_shape']==[T,128]
        assert len(R)>=8
        start=r['logits_offset']//4
        lg=weights[start:start+T*128].reshape(T,128)
        prob=np.exp(lg-lg.max(axis=1,keepdims=True)); prob/=prob.sum(axis=1,keepdims=True)
        row=np.arange(T)
        native_scores=prob[row[:,None],native]
        orig=native_scores.sum(axis=1)
        is_native=np.zeros_like(prob,dtype=bool)
        is_native[row[:,None],native]=True
        nsum=float(orig.sum())
        top1=native[row,np.argmax(native_scores,axis=1)]
        assert np.allclose(prob[row,top1],prob.max(axis=1))
        mandatory={int(e) for e in top1}
        shape_counts[T]+=1
        stats['native32_decode_loads']+=loads32
        layer_counts[layer]+=1
        def trajectory(resident, ceiling, prices):
            assert len(prices)==1
            keep=set(resident)
            ready=np.zeros(128,dtype=bool); ready[list(keep)]=True
            left=np.array(sorted(set(dst)-keep),dtype=int)
            method, a, b, *knobs = ceiling or (None, None, None)
            low=prices[0]*(T if method in ('relative','native','mixed','guardmix') else nsum)
            for _ in range(16):
                if not len(left):
                    break
                pool=np.flatnonzero(ready)
                scores=prob[:,pool]
                if method in ('native','mixed','guardmix'):
                    ids_cur=pool[np.argpartition(-scores,K-1,axis=1)[:,:K]]
                    sc_cur=prob[row[:,None],ids_cur]
                    kth_id=ids_cur[row,np.argmin(sc_cur,axis=1)]
                    cut=prob[row,kth_id]
                    picked_native=np.sum(sc_cur*is_native[row[:,None],ids_cur],axis=1)
                    raw_gain=np.maximum(0,prob[:,left]-cut[:,None])
                    id_gain=np.maximum(0,prob[:,left]*is_native[:,left]-(cut*is_native[row,kth_id])[:,None])
                    id_gain=np.where(raw_gain>0,id_gain,0)
                    if method=='guardmix':
                        share=knobs[0]
                        gain=(share*id_gain+(1-share)*raw_gain)/orig[:,None]
                        covered=sc_cur.sum(axis=1)/orig
                    elif method=='mixed':
                        gain=(id_gain+raw_gain)*.5/orig[:,None]
                        covered=(picked_native+sc_cur.sum(axis=1))*.5/orig
                    else:
                        gain=id_gain/orig[:,None]
                        covered=picked_native/orig
                    deficit=np.maximum(1-b-covered,0)
                else:
                    kth=np.partition(scores,-K,axis=1)[:,-K:]
                    gain=np.maximum(0,prob[:,left]-kth.min(axis=1)[:,None])
                    deficit=np.maximum((1-(b or 0))*orig-kth.sum(axis=1),0)
                    if method=='relative':
                        gain=gain/orig[:,None]
                        deficit=deficit/orig
                utility=gain.sum(axis=0)
                if a:
                    utility+=a*np.minimum(raw_gain/orig[:,None] if method=='guardmix' else gain,deficit[:,None]).sum(axis=0)
                j=int(np.argmax(utility));g=float(utility[j])
                if g <= low:break
                ready[left[j]]=True
                left=np.delete(left,j)
            pool=np.flatnonzero(ready)
            sv=prob[:,pool]
            sel=np.argsort(-sv,axis=1,kind='stable')[:,:K]
            ids=pool[sel]
            vals=np.take_along_axis(sv,sel,axis=1)
            losses=np.maximum((orig-vals.sum(axis=1))/orig,0)
            top1_changes=~(ids==top1[:,None]).any(axis=1)
            needed=set(ids.flat)
            tv=np.maximum(1-(vals*is_native[row[:,None],ids]).sum(axis=1)/orig,0)
            return [(needed,losses,top1_changes,tv)]
        if mode=='frozen':
            cases={}
            for protected in (False,True):
                subset=[(tag,price) for tag,price,on in settings if on==protected]
                for (tag,_),choice in zip(subset,trajectory(R,protected,[price for _,price in subset])):
                    cases[tag]=(R,*choice)
        else:
            cases={}
            for tag,price,protected in settings:
                state=cp[tag][layer]
                resident={i for i in state if i<128}
                assert len(resident)>=8
                needed,losses,flips,tv=trajectory(resident,protected,[price])[0]
                actual=advance(state,sorted(needed),32)
                if actual!=len(needed-resident):
                    stats[f'{tag}_wave_refills']+=actual-len(needed-resident)
                cases[tag]=(resident,needed,losses,flips,tv)
        for tag,(resident,needed,losses,flips,tv) in cases.items():
            m=metrics[tag]
            m['miss'].append(len(needed-resident));m['union'].append(len(needed))
            m['extra'].append(len(mandatory-resident));m['loss'].extend(losses.tolist())
            m['top1_drop'].extend(flips.tolist());m['tv'].extend(tv.tolist())
            m['max_event_loss'].append(float(np.max(losses)))
            m[f'miss_T{T}'].append(m['miss'][-1])
            m[f'loss_T{T}'].extend(losses.tolist())
    if take:
        stats['decode_steps']+=1
        stats['matching_native64_decode_totals']+=count64==batch['expert_loads']
assert all(stats[k]==stats['native64_routes'] for k in ('native64_before_matches','native64_after_matches','native64_wave_load_matches')),stats
assert stats['decode_steps']==stats['matching_native64_decode_totals']==628
def mean(a):return float(np.mean(a))
def out(m):
    x=np.array(m['loss'])
    return dict(events=len(m['miss']), rows=len(x),mean_miss=mean(m['miss']),mean_union=mean(m['union']),
      mean_unresident_mandatory_top1=mean(m['extra']),dropped_top1_rate=mean(m['top1_drop']),
      mean_tv=mean(m['tv']),p95_tv=float(np.quantile(m['tv'],.95)),p99_tv=float(np.quantile(m['tv'],.99)),
      mean_loss=mean(x),p95_loss=float(np.quantile(x,.95)),p99_loss=float(np.quantile(x,.99)),
      fraction_loss_over_5pct=mean(x>.05),fraction_loss_over_10pct=mean(x>.10),
      mean_max_event_loss=mean(m['max_event_loss']),
      by_shape={str(T):dict(mean_miss=mean(m[f'miss_T{T}']),mean_loss=mean(m[f'loss_T{T}'])) for T in (4,8)})
j=dict(source_trace=str(root.parent),excluded=excluded,mode=mode,expert_slots=slots,shape_counts=dict(shape_counts),stats=dict(stats),settings={tag:out(m) for tag,m in metrics.items()})
print('RESULT='+json.dumps(j,separators=(',',':')),flush=True)

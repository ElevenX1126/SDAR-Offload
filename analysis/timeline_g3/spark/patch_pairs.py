"""Four-way paired whole requests. All graph variants prepared during identical warmup."""
from pathlib import Path
p=Path('entry/benchmark.py')
s=p.read_text()
s=s.replace('        for item_id in ITEM_IDS:', '''        modes = os.environ.get("SDAR_PAIR_MODES","")
        schedule = []
        for q,item_id in enumerate(ITEM_IDS):
            if not modes:
                schedule.append((item_id,None))
            elif len(modes)==4 and len(set(modes))==4:
                # Williams design, balanced across position and predecessor.
                pattern=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))[q%4]
                schedule.extend((item_id,int(modes[i])) for i in pattern)
            else:
                schedule.extend((item_id,int(m)) for m in (modes if q%2==0 else modes[::-1]))
        for item_id,mode in schedule:''')
s=s.replace('            reply, times = stream_request(','''            if mode is not None:
                rid += f"-gmode{mode}"
            reply, times = stream_request(''')
s=s.replace('"rid": rid, "item_id": item_id,','"rid": rid, "item_id": item_id, "graph_mode":mode,')
assert 'for item_id,mode in schedule:' in s and 'rid +=' in s and '"graph_mode":mode' in s
compile(s,str(p),'exec')
p.write_text(s)

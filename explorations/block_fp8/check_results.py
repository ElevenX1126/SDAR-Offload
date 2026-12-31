"""Standard-library, offline audit of the small Phase 2 evidence files."""
import argparse
from hashlib import sha256
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
MODELS = ("Qwen3-30B-A3B-Instruct-2507", "SDAR-30B-A3B-Chat")
ROW = 4718592


def check(data,code=HERE,phase1=None):
    if not __debug__:
        raise RuntimeError("Use normal Python mode for the assertions in this audit")
    result=[]
    for job in ["pack","verify"]:
        assert (data/(job+".exit")).read_text().strip()=="0",job
        for line in (data/(job+".sha256")).read_text().splitlines():
            digest,file = line.split()
            assert sha256((code/file).read_bytes()).hexdigest()==digest, file
    log=(data/"verify.log").read_text()
    assert log.count("O_DIRECT summary registered_shards=1 fallbacks=0")==4
    assert "ALL_VERIFIED" in log and "ALL_PACKS_VERIFIED" in (data/"pack.log").read_text()
    for name in MODELS:
        q=name+"-Experts-FP8-B128"
        m=json.loads((data/"packs"/q/"manifest.json").read_text())
        f=json.loads((data/(name+".forward.json")).read_text())
        s=json.loads((data/(name+".slots.json")).read_text())
        assert s["model"]==f["model"]==m["model"] and Path(m["model"]).name==q
        assert m["row_bytes"]==ROW and m["bytes"]==ROW*48*128
        assert m["scale_bytes"]==48*128*1152 and m["projections"]==18432
        assert m["order"]==["gate","up","down"]
        assert m['packed_sha256'] in (data/"pack.log").read_text()
        if phase1:
            prior=json.loads((phase1/(name+".conversion.json")).read_text())
            assert all(prior['output_sha256'][key]==val for key,val in m["source_sha256"].items())
            assert len(m["source_sha256"])==prior["shards"]+2
        for record in [f,s]:
            assert record['passed'] and record['direct'] and record['mode']=='baseline'
            assert record['slots']==32 and record['topk']==8 and record['depth']==4
            assert record['scale_table_loads']==1 and record['fallbacks']==0
        assert s['resident_bf16']==435
        assert [r["layer"] for r in s["layers"]]==list(range(48))
        for row in s['layers']:
            assert row["loads"]==row["preadv"]==row["fills"]==128
            assert row["bytes"]==128*ROW and row["buffered"]==0
        for key,total in s["totals"].items():
            assert sum(row[key] for row in s["layers"])==total
        assert [r["case"] for r in f["steps"]]==[
            'cold','hit','mixed','capacity','evict','reload','two_waves','four_waves','after_multi']
        for row,count,waves in zip(f["steps"],[8,0,4,20,32,8,32,96,0],[1,1,1,1,1,1,2,4,1],strict=True):
            assert row["bitwise"] and row["max_abs"]==row["relative_l2"]==0.
            assert row["loads"]==row["preadv"]==row["fills"]==count
            assert row["bytes"]==count*ROW and row["buffered"]==0 and row["waves"]==waves
        result.append(dict(model=name,pack=m,slots=s,forward=f))
        print("PASS",name,s["totals"],"forward checks",len(f["steps"]))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("evidence", type=Path)
    p.add_argument("--phase1",type=Path)
    a=p.parse_args()
    check(a.evidence,phase1=a.phase1)

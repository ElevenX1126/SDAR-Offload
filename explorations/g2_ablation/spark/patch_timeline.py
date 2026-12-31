"""Apply once to the copy of the 80-question overlay."""
from pathlib import Path
p=Path('overlay/sglang/srt/layers/moe/paged_experts')
def patch(file,edits):
    assert not file.is_symlink()
    s=file.read_text()
    for old,new in edits:
        assert s.count(old)==1,(file,old,s.count(old))
        s=s.replace(old,new)
    compile(s,str(file),'exec')
    file.write_text(s)
patch(p/'ssd_benchmark.py',[
('class BatchMetrics:', '''_timeline = os.getenv("SDAR_TL") == "1"
tl_live = False
_tl_index = 0

def mark(text):
    torch.cuda.nvtx.mark("JOINT|" + text)

class BatchMetrics:'''),
('        metrics = BatchMetrics()', '''        global tl_live, _tl_index
        if _timeline and phase == "decode":
            _tl_index += 1
            if _tl_index == 5:
                torch.cuda.cudart().cudaProfilerStart()
            tl_live = 5 <= _tl_index <= 20
            if tl_live:
                mark(f"FW|{_tl_index}")
        metrics = BatchMetrics()'''),
('            io_end = snapshot()', '''            io_end = snapshot()
            if tl_live:
                mark("END")
                tl_live = False
                if _tl_index == 20:
                    torch.cuda.cudart().cudaProfilerStop()''')
])
patch(p/'executor.py',[
('        # Opt-5A C fast path handles decode', '''        if ssd_benchmark.tl_live:
            ssd_benchmark.mark(f"L|{layer.layer_id}|{T}")
        # Opt-5A C fast path handles decode'''),
('                    lc = pin_lg.float()', '''                    if ssd_benchmark.tl_live:
                        ssd_benchmark.mark("CPU")
                    lc = pin_lg.float()'''),
('            n_dist = _OPT5A_LIB.opt5a_unique_i32(\n                pin_id.data_ptr()', '''            if ssd_benchmark.tl_live:
                ssd_benchmark.mark("CPU")
            n_dist = _OPT5A_LIB.opt5a_unique_i32(
                pin_id.data_ptr()'''),
('        waves = plan_waves(policy=self.policy, distinct=distinct)', '''        if ssd_benchmark.tl_live:
            ssd_benchmark.mark("ROUTED")
        waves = plan_waves(policy=self.policy, distinct=distinct)
        if ssd_benchmark.tl_live:
            ssd_benchmark.mark(f"PLAN|{len(waves)}|{len(distinct)}|{sum(len(w.loads) for w in waves)}")'''),
('            with ssd_benchmark.wave_execution():\n                merged = run_on_slots(', '''            if ssd_benchmark.tl_live:
                ssd_benchmark.mark("SINGLE")
            with ssd_benchmark.wave_execution():
                merged = run_on_slots('''),
('            with ssd_benchmark.wave_execution():\n                merged = self.base_method.apply(','''            if ssd_benchmark.tl_live:
                ssd_benchmark.mark("HOT")
            with ssd_benchmark.wave_execution():
                merged = self.base_method.apply('''),
('        with ssd_benchmark.wave_execution():\n            partial_miss = self.base_method.apply(','''        if ssd_benchmark.tl_live:
            ssd_benchmark.mark("COLD")
        with ssd_benchmark.wave_execution():
            partial_miss = self.base_method.apply('''),
('        out = self._run(layer, dispatch_output)', '''        out = self._run(layer, dispatch_output)
        if ssd_benchmark.tl_live:
            ssd_benchmark.mark("RETURN")''')
])
patch(Path('overlay/bf16_uring_store.py'),[
('            ret = self.lib.uring_submit(self.ring, submitted_sqes)', '''            if ssd_benchmark.tl_live:
                ssd_benchmark.mark(f"ISSUE|{submitted_sqes}")
            ret = self.lib.uring_submit(self.ring, submitted_sqes)
            if ssd_benchmark.tl_live:
                ssd_benchmark.mark("SUBMITTED")'''),
('            batch.inflight_sqes -= got\n            ready_experts', '''            if ssd_benchmark.tl_live:
                ssd_benchmark.mark(f"CQE|{got}")
            batch.inflight_sqes -= got
            ready_experts'''),
('                        ret = self.lib.uring_submit(self.ring, to_sub)', '''                        if ssd_benchmark.tl_live:
                            ssd_benchmark.mark(f"ISSUE|{to_sub}")
                        ret = self.lib.uring_submit(self.ring, to_sub)
                        if ssd_benchmark.tl_live:
                            ssd_benchmark.mark("SUBMITTED")''')
])

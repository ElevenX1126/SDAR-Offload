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
(p/'local_moe.py').write_bytes(Path('local_moe.py').read_bytes())
patch(p/'ssd_benchmark.py',[
('class BatchMetrics:', '''local_mode = int(os.environ.get("SDAR_MOE_LOCAL", "0"))
assert local_mode in (0,1,2,3)
local_max = local_mode
local_warm = False
local_built = 0

class BatchMetrics:'''),
('        self.layers = 0','''        self.local_mode = local_mode
        self.local_built = local_built
        self.local_cold = self.local_hot = self.local_single = 0
        self.layers = 0'''),
('        if not rid.startswith("measure-"):', '''        global local_warm, local_mode
        if not rid.startswith("measure-"):
            local_warm = rid == "warmup" and phase=="decode"'''),
('                decode_active = False\n        if _device_stat is None:', '''                decode_active = False
                local_warm = False
        if "-gmode" in rid:
            local_mode = int(rid.split("-gmode")[-1][0])
            assert 0<=local_mode<=local_max
        if _device_stat is None:''')
])
patch(p/'executor.py',[
('        self._swap_cfg_val = None','''        self._swap_cfg_val = None
        self._local_graphs = {}'''),
('        if ssd_benchmark.decode_active and len(waves) == 1:', '''        local = None
        local_mode = ssd_benchmark.local_mode
        if (local_mode and ssd_benchmark.decode_active and ids_src_ptr and T in (1,4,8)
                and K == 8 and isinstance(self.contract, TritonContract)
                and topk_weights.dtype == torch.float32):
            if ssd_benchmark.local_warm and T not in self._local_graphs:
                from .local_moe import LocalMoE
                self._local_graphs[T] = LocalMoE(self,layer,dispatch_output,T,ssd_benchmark.local_max)
                ssd_benchmark.local_built += 1
            local = self._local_graphs.get(T)
        if ssd_benchmark.decode_active and len(waves) == 1:'''),
('                            layer, dispatch_output, wave, T, K, E, ids_src_ptr, w_src_ptr\n','                            layer, dispatch_output, wave, T, K, E, ids_src_ptr, w_src_ptr, local\n'),
('self, layer, dispatch_output, wave, T: int, K: int, E: int, ids_src_ptr: int, w_src_ptr: int','self, layer, dispatch_output, wave, T: int, K: int, E: int, ids_src_ptr: int, w_src_ptr: int, local=None'),
('                merged = run_on_slots(\n                    self.base_method,','''                if local is not None and local_mode>=2 and not has_masked:
                    local.x.copy_(dispatch_output.hidden_states)
                    local.slot_w.copy_(dispatch_output.topk_output.topk_weights)
                    if ssd_benchmark._batch_metrics is not None:
                        ssd_benchmark._batch_metrics.local_single += 1
                    return StandardCombineInput(hidden_states=local.play("single"))
                merged = run_on_slots(
                    self.base_method,'''),
('''                merged = self.base_method.apply(
                    layer=layer, dispatch_output=hit_dispatch
                ).hidden_states''','''                if local is not None:
                    local.x.copy_(dispatch_output.hidden_states)
                if local is not None and ssd_benchmark.local_mode>=3:
                    merged = local.play("hot")
                    if ssd_benchmark._batch_metrics is not None:
                        ssd_benchmark._batch_metrics.local_hot += 1
                else:
                    merged = self.base_method.apply(
                        layer=layer, dispatch_output=hit_dispatch
                    ).hidden_states
                    if local is not None:
                        local.hot_out.copy_(merged)'''),
('            partial_miss = self.base_method.apply(\n                layer=layer, dispatch_output=miss_dispatch','''            if local is not None:
                if ssd_benchmark._batch_metrics is not None:
                    ssd_benchmark._batch_metrics.local_cold += 1
                return StandardCombineInput(hidden_states=local.play("cold"))
            partial_miss = self.base_method.apply(
                layer=layer, dispatch_output=miss_dispatch''')
])

"""Spark 16 functional checks. No model generation, performance or evaluation runs."""
import argparse
import fcntl
import json
import os
import time
from contextlib import ExitStack
from pathlib import Path
import torch
from safetensors import safe_open
from pack import MODELS

ROOT = Path(__file__).resolve().parent
SPEC = (48,128,2048,768)
K = 32
ROW = 4718592


def setup(model):
    import sglang
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
    from sglang.srt.layers.moe.utils import initialize_moe_config
    from sglang.srt.runtime_context import get_model, get_exec
    from sglang.srt.layers.moe.paged_experts import method, dio, ssd_benchmark, ssd_store
    from pager_timing import install
    import parallel_store

    assert sglang.__version__ == '0.5.23' and torch.cuda.get_device_capability() == (12,1)
    assert os.environ["SDAR_HIT_FIRST_MODE"] == "baseline" and dio.enabled()
    for module in (parallel_store,method,ssd_store):
        assert Path(module.__file__).resolve().is_relative_to(ROOT/"overlay")
    server = ServerArgs(model_path=str(model), dtype='bfloat16', moe_runner_backend='triton',
                        disable_cuda_graph=True, disable_radix_cache=True, max_running_requests=1,
                        attention_backend='flashinfer', disable_overlap_schedule=True,
                        enable_paged_experts=True, paged_experts_num_resident=K,
                        trust_remote_code=model.name.startswith('SDAR'))
    set_global_server_args_for_scheduler(server)
    initialize_moe_config()
    assert get_model().model_path == str(model) and get_exec().moe.moe_runner_backend == 'triton'
    assert get_exec().moe.paged_experts_num_resident == K
    install(4)
    ssd_benchmark._device_stat = Path(os.environ['EXPERT_BENCH_DEVICE_STAT'])
    print("READY", model, sglang.__version__, torch.__version__, torch.cuda.get_device_name(), flush=True)


def make_paged(config, layer_id):
    from sglang.srt.layers.moe.paged_experts.method import PagedExpertsMoEMethod
    from sglang.srt.layers.moe.paged_experts.formats import Fp8BlockFormat, format_for
    from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
    from sglang.srt.layers.quantization.fp8 import Fp8Config,Fp8MoEMethod
    from parallel_store import ParallelExpertStore
    layer = torch.nn.Module()
    layer.layer_id = layer_id
    layer.moe_tp_size = 1
    layer.num_experts = layer.num_local_experts = 128
    layer.top_k = 8
    layer.intermediate_size_per_partition = 768
    layer.hidden_size = 2048
    layer.moe_runner_config = MoeRunnerConfig(num_experts=128, num_local_experts=128,
        num_fused_shared_experts=0, hidden_size=2048, intermediate_size_per_partition=768,
        layer_id=layer_id, top_k=8, params_dtype=torch.bfloat16, activation="silu",
        routed_scaling_factor=1., gate_up_interleaved=False)
    quant = Fp8Config.from_config(config['quantization_config'])
    base = Fp8MoEMethod(quant)
    fmt = format_for(layer, base)
    assert isinstance(fmt, Fp8BlockFormat)
    pager = PagedExpertsMoEMethod(base, fmt, 128, K, graphs=False)
    layer.quant_method = pager
    with torch.device('cuda'):
        pager.create_weights(layer,128,2048,768,torch.bfloat16)
    pager.create_moe_runner(layer, layer.moe_runner_config)
    pager.process_weights_after_loading(layer)
    assert isinstance(pager.store, ParallelExpertStore) and pager.store.reader.depth == 4
    assert pager.store.packed is not None and layer.w13_weight.is_cuda
    assert pager.base_method.runner.runner_backend.is_triton()
    assert pager.executor.hit_first_mode == 'baseline'
    return layer,pager


def reference(shards,index,layer,experts):
    # Reconstruct from the Phase 1 HF shards, without pack offsets or the runtime scale table.
    def read(expert,projection,suffix):
        key = f'model.layers.{layer}.mlp.experts.{expert}.{projection}_proj.weight{suffix}'
        return shards[index[key]].get_tensor(key)
    tensors = {}
    for name,names in [('w13_weight',('gate','up')),('w2_weight',('down',))]:
        for suffix in ('','_scale_inv'):
            parts = [torch.stack([read(e,p,suffix) for e in experts]) for p in names]
            tensors[name+suffix] = torch.cat(parts,1) if len(parts)>1 else parts[0]
    return tensors


def metrics(m,count):
    assert m.pager_buffered_reads == 0
    assert m.pager_read_calls == m.pager_slot_fill_calls == count, vars(m)
    assert m.pager_read_bytes == count*ROW
    return dict(loads=count, preadv=m.pager_read_calls, bytes=m.pager_read_bytes,
                fills=m.pager_slot_fill_calls, buffered=m.pager_buffered_reads)


def verify_layer(src,index,config,i):
    from sglang.srt.layers.moe.paged_experts import ssd_benchmark as monitor, dio
    layer,pager = make_paged(config,i)
    store = pager.store
    proc,device = 0,0
    for group in range(4):
        # Permute both logical ids and destination slots. Every slot is overwritten 4 times.
        ids = [((group*K+j)*37+17*i)%128 for j in range(K)]
        loads = [(e,(j*7+group*5)%K) for j,e in enumerate(ids)]
        ordered = [e for e,slot in sorted(loads,key=lambda p:p[1])]
        expected = reference(src,index,i,ordered)
        if group == 0:
            m = monitor.BatchMetrics()
        monitor._batch_metrics = m
        before = monitor.snapshot()
        try:
            store.page_in(layer,loads)
            torch.cuda.synchronize()
        finally:
            monitor._batch_metrics = None
        now = monitor.snapshot()
        proc += now[0]-before[0]
        device += now[1]-before[1]
        # Compare weights as raw bytes, and scales in exactly the same way.
        for name,tensor in expected.items():
            got = getattr(layer,name).detach().view(torch.uint8).cpu()
            assert torch.equal(got,tensor.view(torch.uint8)), (i,group,name)
        del expected,got,tensor
    assert store.loads == 128 and store.bytes_read == 128*ROW
    fd = dio.fd(store.packed.path)
    assert fcntl.fcntl(fd,fcntl.F_GETFL) & os.O_DIRECT
    return dict(layer=i, process_read_bytes=proc, device_read_bytes=device,
                **metrics(m,128))


def verify_forwards(src,index,config):
    from sglang.srt.layers.moe.paged_experts import ssd_benchmark as monitor
    from sglang.srt.layers.moe.paged_experts.runners import runner_config,TRITON
    from sglang.srt.layers.moe.moe_runner.triton import fused_experts_none_to_triton,TritonMoeQuantInfo
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
    layer,pager = make_paged(config,8)
    wt = reference(src,index,8,list(range(128)))
    # Full logical layer is a test oracle only, the paged layer remains at K=32.
    oracle = TritonMoeQuantInfo(w13_weight=wt['w13_weight'].cuda(), w2_weight=wt['w2_weight'].cuda(),
        w13_scale=wt['w13_weight_scale_inv'].cuda(), w2_scale=wt['w2_weight_scale_inv'].cuda(),
        block_shape=[128,128], use_fp8_w8a8=True)
    del wt
    full = runner_config(layer.moe_runner_config,128)
    reports = []
    steps = [('cold',1,0,8), ('hit',1,0,8), ('mixed',1,4,8), ('capacity',4,0,32),
             ('evict',4,32,32), ('reload',1,0,8), ('two_waves',8,0,64),
             ('four_waves',128,0,128), ('after_multi',1,120,8)]
    for label,t,start,n in steps:
        x = torch.randn(t,2048,device='cuda',dtype=torch.bfloat16)
        ids = (torch.arange(t*8,device='cuda',dtype=torch.int32)%n+start).reshape(t,8)
        logits = torch.randn(t,128,device='cuda')
        w = logits.gather(1,ids.long()).softmax(-1).contiguous()
        dispatch = StandardDispatchOutput(hidden_states=x,hidden_states_scale=None,
            topk_output=StandardTopKOutput(topk_weights=w,topk_ids=ids,router_logits=logits))
        m = monitor.BatchMetrics()
        monitor._batch_metrics = m
        try:
            output = pager.apply(layer,dispatch).hidden_states
            torch.cuda.synchronize()
        finally:
            monitor._batch_metrics = None
        ref = TRITON.finish(fused_experts_none_to_triton(dispatch,oracle,full).hidden_states,x,1.)
        a,b = output.float().flatten(),ref.float().flatten()
        report = dict(case=label, t=t, waves=m.waves, relative_l2=float((a-b).norm()/b.norm()),
                      max_abs=float((a-b).abs().max()), bitwise=torch.equal(output,ref),
                      **metrics(m,m.expert_loads))
        print("FORWARD",report,flush=True)
        assert m.waves == max(1,n//K) and torch.isfinite(output).all()
        if label in ('cold','hit','mixed','evict','reload','after_multi'):
            assert m.expert_loads == dict(cold=8,hit=0,mixed=4,evict=32,reload=8,after_multi=0)[label]
        assert report['relative_l2'] < .001, report
        reports.append(report)
    return reports


@torch.inference_mode()
def run(name,check):
    from sglang.srt.layers.moe.paged_experts import ssd_store, dio
    from sglang.srt.layers.moe.paged_experts.fp8_layout import load_pack
    torch.manual_seed(20261229)
    model = Path('/path/to/models')/(name+'-Experts-FP8-B128')
    config = json.loads((model/'config.json').read_text())
    index = json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    setup(model)
    paths = sorted(set(index.values()))
    record = dict(model=str(model), slots=K, topk=8, depth=4, direct=True,
                  device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                  mode=os.environ['SDAR_HIT_FIRST_MODE'],check=check)
    with ExitStack() as stack:
        src = {f:stack.enter_context(safe_open(model/f,framework="pt",device="cpu")) for f in paths}
        if check == 'forward':
            record['steps'] = verify_forwards(src,index,config)
        else:
            names = {k for k in index if '.experts.' not in k}
            seen = set()
            for k,value in ssd_store.resident_weights([model/f for f in paths]):
                assert k in names and k not in seen and value.dtype == torch.bfloat16
                seen.add(k)
            assert names == seen and len(seen)==435
            record['resident_bf16'] = len(seen)
            rows = []
            for i in range(48):
                rows.append(verify_layer(src,index,config,i))
                if (i+1)%4==0:
                    print("CHECKED",i+1,"layers", (i+1)*128,"experts",flush=True)
            record['layers'] = rows
            record['totals'] = {k:sum(r[k] for r in rows) for k in rows[0] if k!='layer'}
    assert dio._fallbacks[0] == 0 and load_pack.cache_info().misses == 1
    record.update(fallbacks=dio._fallbacks[0], scale_table_loads=load_pack.cache_info().misses,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),passed=True)
    with (ROOT/f'{name}.{check}.json').open('x') as f:
        json.dump(record,f,indent=2)
    print("VERIFIED",check,name,record.get('totals',''),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    p.add_argument("check", choices=("forward","slots"))
    args = p.parse_args()
    assert __debug__ and (ROOT/'pack.exit').read_text().strip()=="0"
    run(args.model,args.check)

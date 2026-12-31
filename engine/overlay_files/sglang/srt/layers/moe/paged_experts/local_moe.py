"""32-slot BF16, one request. Graphs are per (executor, T), captured only at warmup."""
import torch

class LocalMoE:
    def __init__(self, ex, layer, dispatch, t, max_mode):
        # All input addresses belong to this executor; no aliases to outer graph buffers.
        x = self.x = torch.empty_like(dispatch.hidden_states)
        self.outputs = {}
        self.graphs = {}
        self.owners = (layer.w13_weight, layer.w2_weight, ex._gpu_hit_ids, ex._gpu_hit_w,
                       ex._gpu_miss_ids, ex._gpu_miss_w, ex._gpu_keep_hit, ex._gpu_slots)
        self.slot_w = torch.empty_like(dispatch.topk_output.topk_weights)
        assert x.shape == (t,2048) and x.dtype == torch.bfloat16 and self.slot_w.dtype == torch.float32
        assert layer.w13_weight.shape == (32,1536,2048) and layer.w2_weight.shape == (32,2048,768)
        assert dispatch.hidden_states_scale is None and dispatch.hidden_states_pre_quant is None
        assert ex.hit_first_mode == 'overlap'
        meta = dispatch.topk_output._replace(router_logits=None)
        def apply(ids, w):
            d = dispatch._replace(hidden_states=x, topk_output=meta._replace(topk_ids=ids, topk_weights=w))
            return ex.base_method.apply(layer=layer,dispatch_output=d).hidden_states
        def finish(y):
            return ex.contract.finish(merged=y,hidden_states=x,routed_scaling_factor=ex.routed_scaling_factor)
        def hit():
            return apply(ex._gpu_hit_ids[:t],ex._gpu_hit_w[:t])
        def cold():
            misses=apply(ex._gpu_miss_ids[:t],ex._gpu_miss_w[:t])
            torch.where(ex._gpu_keep_hit[:t],self.hot_out,misses,out=self.hot_out)
            return finish(self.hot_out)
        def single():
            return finish(apply(ex._gpu_slots[:t],self.slot_w))
        # Capture on a side stream before submitting any read for this layer.
        prev = torch.cuda.current_stream(x.device)
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(prev)
        with torch.cuda.stream(stream):
            x.zero_()
            self.slot_w.fill_(0.125)
            for ids,w in [(ex._gpu_hit_ids,ex._gpu_hit_w),(ex._gpu_miss_ids,ex._gpu_miss_w),(ex._gpu_slots,self.slot_w)]:
                ids[:t].zero_()
                w[:t].fill_(0.125)
            ex._gpu_keep_hit[:t].fill_(True)
            self.hot_out=hit()
            cold()
            single()
            stream.synchronize()
            def record(kind, fn):
                g=torch.cuda.CUDAGraph()
                g.capture_begin(capture_error_mode='thread_local')
                try:
                    y=fn()
                finally:
                    g.capture_end()
                self.graphs[kind]=g
                self.outputs[kind]=y
                return y
            if max_mode>=3:
                self.hot_out=record('hot',hit)
            record('cold',cold)
            if max_mode>=2:
                record('single',single)
            stream.synchronize()
        prev.wait_stream(stream)

    def play(self,kind):
        self.graphs[kind].replay()
        return self.outputs[kind]

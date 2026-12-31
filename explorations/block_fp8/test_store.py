"""Fast CPU regression exercises the generated pager, with tiny cross-shard fixtures."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from pack import build
from sglang.srt.layers.moe.paged_experts import ssd_store
from sglang.srt.layers.moe.paged_experts.fp8_layout import (
    CONFIG, FP8, INDEX, Layout, PROJECTIONS, SCALES, WEIGHTS, load_pack, sha)
import parallel_store

SPEC = Layout(2, 64, 256, 128)
torch.set_num_threads(2)


def layer_for(layer, fp8=True):
    out = SimpleNamespace(layer_id=layer)
    for name, shape in SPEC.shapes().items():
        if name.endswith("_scale_inv") and not fp8:
            continue
        dtype = torch.float32 if name.endswith("_scale_inv") else (FP8 if fp8 else torch.bfloat16)
        setattr(out, name, torch.empty((32,*shape), dtype=dtype))

    def native(param, loaded_weight, weight_name, shard_id, expert_id):
        dest = param[expert_id]
        if shard_id != "w2":
            dest = dest.chunk(2)[int(shard_id == "w3")]
        dest.copy_(loaded_weight)
    out._weight_loader_impl = native
    return out


def fixture(path, fp8):
    path.mkdir()
    cfg = dict(hidden_size=256, moe_intermediate_size=128, num_hidden_layers=2, num_experts=64)
    if fp8:
        cfg["quantization_config"] = dict(quant_method="fp8", weight_block_size=[128,128],
                                         activation_scheme="dynamic", fmt="e4m3")
    (path/CONFIG).write_text(json.dumps(cfg))
    shards = [{"model.norm.weight": torch.ones(256, dtype=torch.bfloat16)}, {}, {}, {}]
    rng = torch.Generator().manual_seed(222)
    for l in range(2):
        for e in range(64):
            for i, name in enumerate(PROJECTIONS):
                k = f"model.layers.{l}.mlp.experts.{e}.{name}_proj.weight"
                w = torch.randn((256,128) if i == 2 else (128,256), generator=rng)
                shards[(e+i)%4][k] = w.to(FP8 if fp8 else torch.bfloat16)
                if fp8:
                    shards[(e+i+2)%4][k+"_scale_inv"] = torch.full(
                        (2,1) if i == 2 else (1,2), float(1+l*1000+e*3+i))
    index = {}
    refs = {}
    for j,tensors in enumerate(shards):
        name = f"shard{j}.safetensors"
        save_file(tensors, path/name)
        index.update({k:name for k in tensors})
        refs.update(tensors)
    (path/INDEX).write_text(json.dumps({"weight_map": index}))
    return dict(status="verified", destination=str(path),
                output_sha256={f.name:sha(f) for f in path.iterdir()}), refs


class TestPager(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name).resolve()
        cls.packs = root/"packs"
        cls.model,cls.bf = root/"fp8", root/"bf16"
        cls.info,cls.refs = fixture(cls.model, True)
        _,cls.old = fixture(cls.bf,False)
        os.environ.update(SDAR_FP8_PACK_ROOT=str(cls.packs), SGLANG_EXPERT_READ_DEPTH="4")
        if os.environ.get("TEST_REAL_DIRECT") != "1":
            os.environ["SDAR_SSD_O_DIRECT"]="0"
        cls.record = build(cls.model, cls.packs, cls.info)

    @classmethod
    def tearDownClass(cls):
        load_pack.cache_clear()
        cls.tmp.cleanup()

    def test_resident(self):
        for d in (self.bf, self.model):
            resident = dict(ssd_store.resident_weights(d.glob("*.safetensors")))
            self.assertEqual(list(resident), ["model.norm.weight"])
            self.assertEqual(resident["model.norm.weight"].dtype, torch.bfloat16)

    def match(self, layer, loads, refs, fp8):
        for e,s in loads:
            for i,p in enumerate(PROJECTIONS):
                key = f"model.layers.{layer.layer_id}.mlp.experts.{e}.{p}_proj.weight"
                for suffix in (["","_scale_inv"] if fp8 else [""]):
                    actual = getattr(layer, ("w2_weight" if i==2 else "w13_weight")+suffix)[s]
                    if i < 2:
                        actual = actual.chunk(2)[i]
                    self.assertTrue(torch.equal(actual.view(torch.uint8), refs[key+suffix].view(torch.uint8)),key)

    def test_slots(self):
        for store in (ssd_store.SSDExpertStore, parallel_store.ParallelExpertStore):
            for layer_id in (0,1):
                layer = layer_for(layer_id)
                backend = store(self.model,layer,64,32)
                count = 0
                for loads in ([(i,(i*7)%32) for i in range(32)], [],
                              [(63-i,(i*11)%32) for i in range(32)],
                              [(0,0),(9,31),(63,8),(27,5),(42,4)]):
                    backend.page_in(layer,loads)
                    count += len(loads)
                    self.match(layer,loads,self.refs,True)
                    self.assertEqual(backend.loads,count)
                    self.assertEqual(backend.bytes_read,count*SPEC.row)
                with self.assertRaises(ValueError):
                    backend.page_in(layer,[(64,0)])
                with self.assertRaises(ValueError):
                    backend.page_in(layer,[(0,-1)])

    def test_bf16(self):
        for store in (ssd_store.SSDExpertStore,parallel_store.ParallelExpertStore):
            layer = layer_for(1,False)
            backend = store(self.bf,layer,64,32)
            loads = [(37,0),(2,31),(49,9),(60,8),(3,17)]
            backend.page_in(layer,loads)
            self.match(layer,loads,self.old,False)
            self.assertEqual(backend.bytes_read,2*SPEC.row*len(loads))

    def test_guards(self):
        with self.assertRaises(ValueError):
            build(self.model,self.packs,self.info)
        d = self.packs/self.model.name
        for f in (d/SCALES, d/WEIGHTS, self.model/CONFIG, self.model/"shard0.safetensors"):
            raw, st = f.read_bytes(), f.stat()
            try:
                f.write_bytes(raw[:-1])
                load_pack.cache_clear()
                with self.assertRaises((ValueError, OSError)):
                    ssd_store.SSDExpertStore(self.model,layer_for(1),64,32)
            finally:
                f.write_bytes(raw)
                os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
                load_pack.cache_clear()
        layer = layer_for(0)
        layer.w2_weight_scale_inv = layer.w2_weight_scale_inv.bfloat16()
        with self.assertRaises(ValueError):
            ssd_store.SSDExpertStore(self.model,layer,64,32)

    def test_short_read(self):
        backend = parallel_store.ParallelExpertStore(self.model,layer_for(0),64,32)
        with patch.object(parallel_store.os, "preadv", return_value=0):
            with self.assertRaises(OSError):
                backend.page_in(layer_for(0),[(1,0),(2,1)])
        self.assertEqual(backend.loads,0)

    def test_blocks(self):
        self.assertEqual(self.record["scale_bytes"],SPEC.size//4096)
        self.assertEqual(self.record["projections"],2*64*3)
        self.assertEqual(Layout(48,128,2048,768).row,4718592)
        self.assertEqual(Layout(48,128,2048,768).size,27*2**30)


if __name__ == "__main__":
    unittest.main(verbosity=2)

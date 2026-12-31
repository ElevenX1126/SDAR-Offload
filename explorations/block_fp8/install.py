"""Build a separate SGLang overlay and benchmark helpers. No edits to the source."""
import argparse
import difflib
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
PAGER = Path("sglang/srt/layers/moe/paged_experts")
ORIGINAL = {
    "method.py": "a358d2bc0431722e943cd1e5140b19f0490731422292c936a8fcffcbf2f153c0",
    "ssd_store.py": "22dc2e09bf1a40cae21ee34cabb5b7f4c29b56ce22da371a76facfe3441f4fff",
}


def one(src, before, after):
    if src.count(before) != 1:
        raise RuntimeError(f"Incompatible source at {before[:95]}")
    return src.replace(before, after, 1)


def method(src):
    src = one(src, "    UnquantizedFormat,", "    UnquantizedFormat,\n    Fp8BlockFormat,")
    start = src.index("            if (\n", src.index("        if ssd_experts_enabled():"))
    end = src.index("            self.store = SSDExpertStore(", start)
    body = '''            bf16 = (
                isinstance(self.format, UnquantizedFormat)
                and set(self.checkpoint_params) == {"w13_weight", "w2_weight"}
                and layer.w13_weight.dtype == layer.w2_weight.dtype == torch.bfloat16
            )
            block_fp8 = (
                isinstance(self.format, Fp8BlockFormat)
                and self.base_method.quant_config.weight_block_size == [128, 128]
                and self.base_method.quant_config.activation_scheme == "dynamic"
                and layer.w13_weight.dtype == torch.float8_e4m3fn
                and set(self.checkpoint_params) == {
                    "w13_weight", "w2_weight", "w13_weight_scale_inv", "w2_weight_scale_inv"
                }
            )
            if (self.graphs or self.contract.repacks or not (bf16 or block_fp8)
                    or get_exec().moe.moe_runner_backend != "triton"):
                raise RuntimeError("SSD experts require eager Triton BF16 or dynamic block-128 E4M3")
'''
    src = src[:start] + body + src[end:]
    return one(src, "            self.base_method.process_weights_after_loading(layer)",
               '''            self.base_method.process_weights_after_loading(layer)
            if self.store.packed is not None:
                from .fp8_layout import validate_slots
                validate_slots(layer, self.num_resident, expert_params(layer, self.num_resident),
                               self.store.packed.spec)''')


def ssd(src):
    src = one(src, "from sglang.srt.layers.moe.paged_experts import dio",
              "from sglang.srt.layers.moe.paged_experts import dio\nfrom .fp8_layout import PackedRows")
    src = one(src, "if EXPERT_TENSOR.fullmatch(name):",
              'if EXPERT_TENSOR.fullmatch(name.removesuffix("_scale_inv")):')
    src = one(src, "one BF16 projection at a time", "from BF16 projections or packed E4M3 experts")
    start = src.index("        index = expert_index(model_dir)")
    end = src.index("        self.layer_id = layer.layer_id", start)
    src = src[:start] + '''        self.packed = None
        if layer.w13_weight.dtype == torch.float8_e4m3fn:
            self.packed = PackedRows(model_dir, layer, num_experts, slots)
            dio.note_shard(self.packed.path, (), self.packed.spec.size)
        else:
            index = expert_index(model_dir)
            self.rows = tuple(
                tuple(index[layer.layer_id, expert, projection] for projection, _, _ in self.PROJECTIONS)
                for expert in range(num_experts)
            )
''' + src[end:]
    return one(src, "    def page_in(self, layer, loads):", '''    def _fill_packed(self, layer, entry, view):
        self.packed.fill(layer, entry, view)
        self.bytes_read += self.packed.spec.row
        self.loads += 1

    def page_in(self, layer, loads):
        if self.packed is not None:
            for entry in self.packed.entries(loads):
                path, offset, size, _ = entry[-1]
                if dio.enabled():
                    if dio.window(path, offset, size) != (offset, size, 0):
                        raise OSError("Expected an aligned O_DIRECT FP8 expert")
                    view = dio.read(path, offset, size)
                    if view is None:
                        raise OSError("O_DIRECT FP8 expert read failed")
                else:
                    with path.open("rb") as shard:
                        view = bytearray(os.pread(shard.fileno(), size, offset))
                self._fill_packed(layer, entry, view)
            return''')


def parallel(src):
    src = one(src, "        span = dio.window(path, offset, size)",
              '''        span = dio.window(path, offset, size)
        if len(entry) == 3 and dio.enabled() and span != (offset, size, 0):
            raise OSError("Expected an aligned O_DIRECT FP8 expert")''')
    src = one(src, "        self.largest_projection = max(location[2] for row in self.rows for location in row)",
              '''        self.largest_projection = (self.packed.spec.row if self.packed is not None
                                   else max(location[2] for row in self.rows for location in row))''')
    if "    def submit_loads(" in src:
        src = one(src, "        projections = (\n", '''        if self.packed is not None:
            if queue_all:
                raise RuntimeError("Packed FP8 requires the bounded baseline reader")
            return self.reader.submit(self.packed.entries(loads), self.largest_projection)
        projections = (
''')
        return one(src, "    def wait_and_fill(self, layer, loads, batch):", '''    def wait_and_fill(self, layer, loads, batch):
        if self.packed is not None:
            self.reader.wait_and_fill(batch, lambda entry, view: self._fill_packed(layer, entry, view))
            return''')
    return one(src, "        projections = (\n", '''        if self.packed is not None:
            self.reader.load(self.packed.entries(loads), self.largest_projection,
                             lambda entry, view: self._fill_packed(layer, entry, view))
            return
        projections = (
''')


def timing(src):
    return one(src, "    FusedMoE._weight_loader_impl = fill", '''    FusedMoE._weight_loader_impl = fill
    # Count one fused FP8 slot fill per expert, including both scale slices.
    packed_fill = ssd_store.SSDExpertStore._fill_packed

    @wraps(packed_fill)
    def timed_packed(store, *args, **kwargs):
        metrics = ssd_benchmark._batch_metrics
        started = perf_counter()
        result = packed_fill(store, *args, **kwargs)
        if metrics is not None:
            metrics.pager_slot_fill_host_seconds += perf_counter() - started
            metrics.pager_slot_fill_calls += 1
        return result

    ssd_store.SSDExpertStore._fill_packed = timed_packed''')


def build(source, helpers, dest):
    if dest.exists():
        raise FileExistsError(dest)
    delta, versions, replacements = [], {}, {}
    for file, transform in [(PAGER/"method.py", method), (PAGER/"ssd_store.py", ssd),
                            (Path("parallel_store.py"), parallel), (Path("pager_timing.py"), timing),
                            (PAGER/"fp8_layout.py", None)]:
        path = (helpers if file.parent == Path(".") else source)/file
        old = path.read_text() if transform else ""
        digest = hashlib.sha256(old.encode()).hexdigest()
        if file.name in ORIGINAL and digest != ORIGINAL[file.name]:
            raise ValueError(f"Expected Phase 1 base for {path}")
        new = transform(old) if transform else (HERE/file.name).read_text()
        compile(new, str(file), "exec")
        delta.extend(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                         "a/"+str(file) if old else "/dev/null", "b/"+str(file)))
        versions[str(file)] = {"base": digest if old else None, "phase2": hashlib.sha256(new.encode()).hexdigest()}
        replacements[file] = new
    shutil.copytree(source/"sglang", dest/"sglang", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for file, src in replacements.items():
        (dest/file).write_text(src)
    (dest/"phase2.patch").write_text("".join(delta))
    (dest/"sources.json").write_text(json.dumps(versions, indent=2)+"\n")
    print("OVERLAY_READY", dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path, help="parent of sglang/ in the existing overlay")
    p.add_argument("helpers", type=Path, help="directory with parallel_store.py and pager_timing.py")
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    build(a.source, a.helpers, a.dest)

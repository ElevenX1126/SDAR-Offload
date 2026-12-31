"""Pack original BF16 MoE experts into 9.00 MiB contiguous O_DIRECT-aligned blocks."""
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open

SCHEMA = "sdar-experts-bf16-contig-v1"
MODELS_ROOT = Path(os.environ.get("MODEL_ROOT", "/path/to/models"))
PACKS_ROOT = Path(os.environ.get("SDAR_BF16_PACK_ROOT", "/path/to/bf16-packs"))
NAMES = ("Qwen3-30B-A3B-Instruct-2507", "SDAR-30B-A3B-Chat")
RX = re.compile(r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate|up|down)_proj\.weight")
PROJ_IDX = {"gate": 0, "up": 1, "down": 2}
PROJ_BYTES = 768 * 2048 * 2  # 3,145,728 B = 3.00 MiB
ROW_BYTES = PROJ_BYTES * 3   # 9,437,184 B = 9.00 MiB = 2304 * 4096
LAYERS = 48
EXPERTS = 128
TOTAL_BYTES = LAYERS * EXPERTS * ROW_BYTES  # 57,982,058,496 B = 54 GiB


def file_stamp(path: Path):
    st = path.stat()
    return [st.st_size, st.st_mtime_ns]


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pack_one(name: str):
    src = MODELS_ROOT / name
    dst = PACKS_ROOT / name
    if dst.exists():
        print(f"SKIP_EXISTS {dst}", flush=True)
        return
    PACKS_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = PACKS_ROOT / f".{name}.partial"
    if tmp.exists():
        raise FileExistsError(tmp)
    tmp.mkdir()

    t0 = time.monotonic()
    cfg = json.loads((src / "config.json").read_text())
    assert cfg["num_hidden_layers"] == LAYERS and cfg["num_experts"] == EXPERTS
    assert cfg["hidden_size"] == 2048 and cfg["moe_intermediate_size"] == 768
    assert "quantization_config" not in cfg

    idx_path = src / "model.safetensors.index.json"
    wmap = json.loads(idx_path.read_text())["weight_map"]
    by_shard = defaultdict(list)
    for k, sn in wmap.items():
        m = RX.fullmatch(k)
        if m:
            by_shard[sn].append((k, int(m.group(1)), int(m.group(2)), m.group(3)))

    total_projs = sum(len(v) for v in by_shard.values())
    assert total_projs == LAYERS * EXPERTS * 3, total_projs

    bin_path = tmp / "experts.bin"
    fd = os.open(str(bin_path), os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o644)
    os.ftruncate(fd, TOTAL_BYTES)

    written = 0
    seen = set()
    print(f"PACK_START {name} shards={len(by_shard)} total_bytes={TOTAL_BYTES}", flush=True)
    try:
        for si, sn in enumerate(sorted(by_shard), 1):
            with safe_open(src / sn, framework="pt", device="cpu") as sf:
                for k, layer, expert, proj in by_shard[sn]:
                    t = sf.get_tensor(k)
                    assert t.dtype == torch.bfloat16 and t.is_contiguous(), (k, t.dtype)
                    expected_shape = (2048, 768) if proj == "down" else (768, 2048)
                    assert tuple(t.shape) == expected_shape, (k, t.shape)
                    raw = t.view(torch.uint8).numpy().tobytes()
                    assert len(raw) == PROJ_BYTES
                    off = (layer * EXPERTS + expert) * ROW_BYTES + PROJ_IDX[proj] * PROJ_BYTES
                    n = os.pwrite(fd, raw, off)
                    assert n == PROJ_BYTES
                    seen.add((layer, expert, proj))
                    written += 1
            if si % 10 == 0 or si == len(by_shard):
                print(f"  {name} shard {si}/{len(by_shard)} projs={written}/{total_projs} ({time.monotonic()-t0:.1f}s)", flush=True)
        os.fsync(fd)
    finally:
        os.close(fd)

    assert written == total_projs and len(seen) == total_projs
    assert bin_path.stat().st_size == TOTAL_BYTES

    # Byte-exact verification across all 48 layers (4 experts per layer = 192 experts = 576 projections)
    t_ver = time.monotonic()
    vfd = os.open(str(bin_path), os.O_RDONLY | os.O_DIRECT)
    try:
        # Use aligned buffer for O_DIRECT verification too
        buf = torch.empty(ROW_BYTES + 4096, dtype=torch.uint8)
        pad = (-buf.data_ptr()) % 4096
        aligned = memoryview(buf[pad : pad + ROW_BYTES].numpy())
        # Group verify targets by shard to avoid reopening shards
        checks_by_shard = defaultdict(list)
        for l in range(LAYERS):
            for e in (0, 37, 89, 127):
                for proj in ("gate", "up", "down"):
                    k = f"model.layers.{l}.mlp.experts.{e}.{proj}_proj.weight"
                    checks_by_shard[wmap[k]].append((k, l, e, proj))
        verified_projs = 0
        # Read each needed (l, e) once via O_DIRECT and check all 3 projections
        loaded_rows = {}
        for l in range(LAYERS):
            for e in (0, 37, 89, 127):
                off = (l * EXPERTS + e) * ROW_BYTES
                n = os.preadv(vfd, [aligned], off)
                assert n == ROW_BYTES
                loaded_rows[(l, e)] = bytes(aligned)
        for sn, entries in checks_by_shard.items():
            with safe_open(src / sn, framework="pt", device="cpu") as sf:
                for k, l, e, proj in entries:
                    ref = sf.get_tensor(k).view(torch.uint8).numpy().tobytes()
                    p0 = PROJ_IDX[proj] * PROJ_BYTES
                    got = loaded_rows[(l, e)][p0 : p0 + PROJ_BYTES]
                    assert got == ref, f"MISMATCH {name} {k}"
                    verified_projs += 1
        assert verified_projs == LAYERS * 4 * 3
    finally:
        os.close(vfd)

    print(f"  {name} O_DIRECT spot-check {verified_projs}/576 projections PASSED ({time.monotonic()-t_ver:.1f}s), hashing...", flush=True)
    t_hash = time.monotonic()
    packed_sha = sha256_file(bin_path)
    source_files = sorted(set(wmap.values()))
    manifest = {
        "schema": SCHEMA,
        "model": str(src.resolve()),
        "layout": {"layers": LAYERS, "experts": EXPERTS, "hidden": 2048, "intermediate": 768},
        "dtype": "bfloat16",
        "order": ["gate", "up", "down"],
        "proj_bytes": PROJ_BYTES,
        "row_bytes": ROW_BYTES,
        "total_bytes": TOTAL_BYTES,
        "packed_sha256": packed_sha,
        "packed_stamp": file_stamp(bin_path),
        "source_sha256": {
            "config.json": sha256_file(src / "config.json"),
            "model.safetensors.index.json": sha256_file(idx_path),
        },
        "source_stamps": {sn: file_stamp(src / sn) for sn in source_files},
        "verified_projections": verified_projs,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.rename(tmp, dst)
    print(f"PACK_DONE {name} sha256={packed_sha[:16]}... total={time.monotonic()-t0:.1f}s (hash {time.monotonic()-t_hash:.1f}s)", flush=True)


def main():
    for name in NAMES:
        pack_one(name)
    print("ALL_BF16_PACKS_READY", flush=True)


if __name__ == "__main__":
    main()

import fcntl
import json
import shutil
import sys
import tempfile
from pathlib import Path
manifest, src, dst = map(Path, sys.argv[1:])
items = json.loads(manifest.read_text())["files"]
dst.parent.mkdir(parents=True, exist_ok=True)
with (dst.parent / ".sdar30b-stage.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    def verify(p):
        for f in items:
            path = p / f["rfilename"]
            assert path.stat().st_size == f["size"], str(path)
    if dst.exists():
        verify(dst)
        print(f"Reusing verified hot model {dst}", flush=True)
    else:
        verify(src)
        tmp = Path(tempfile.mkdtemp(prefix=".sdar30b-stage-", dir=dst.parent))
        try:
            for f in items:
                name = f["rfilename"]
                dest = tmp / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src / name, dest)
            verify(tmp)
            tmp.rename(dst)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)
        print(f"Populated verified hot model {dst}", flush=True)

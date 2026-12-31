"""Check option and cold-cache selection without launching a model."""
import json
import os
import tempfile
import textwrap
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
from prepare_runner import SELECT


def main():
    with tempfile.TemporaryDirectory() as t, patch.dict(os.environ,
                SDAR_HIT_FIRST_MODE='baseline', SDAR_SSD_O_DIRECT='1'):
        root=Path(t).resolve()
        os.environ['SDAR_FP8_PACK_ROOT']=str(root)
        for mode,stem in [('ar','Qwen3-30B-A3B-Instruct-2507'),('b4','SDAR-30B-A3B-Chat')]:
            name=stem+"-Experts-FP8-B128"
            folder=root/name
            folder.mkdir()
            meta=dict(model=str(root/'models'/name), row_bytes=4718592, schema="sdar-experts-fp8-b128-v1")
            (folder/'manifest.json').write_text(json.dumps(meta))
            with (folder/'experts.bin').open('xb') as f:
                f.truncate(27*1024**3)  # sparse file
            options=dict(model_path='original/'+stem, tokenizer_path='original/'+stem,
                         paged_experts_num_resident=32, dtype="bfloat16",
                         disable_overlap_schedule=True, disable_cuda_graph=True, max_running_requests=1)
            expected={**options,'model_path':meta['model'],'tokenizer_path':meta['model']}
            scope=dict(args=SimpleNamespace(model=mode,depth=4),options=options)
            exec(textwrap.dedent(SELECT),globals(),scope)
            assert options==expected and scope['shards']==[folder/'experts.bin']
            print('PASS',mode,scope['model_name'],scope['shards'][0].name)
            scope['args'].depth=8
            try:
                exec(textwrap.dedent(SELECT),globals(),scope)
            except ValueError:
                continue
            raise AssertionError("Unexpected read depth accepted")
    print("PASS wrong-depth rejection")


if __name__=="__main__":
    main()

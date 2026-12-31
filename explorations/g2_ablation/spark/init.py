from pathlib import Path
import shutil,hashlib
s=Path('../bf16-stage1-20261229').resolve()
sha=s.parent/'mtbench80-bf16-opt-20261229/code_manifest.sha256'
for row in sha.read_text().splitlines():
    h,f=row.split()
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
for folder in ['entry','overlay']:
    shutil.copytree(s/folder,folder,symlinks=True)
for i in ('ids_8cat.txt','manifest_64.json','reference_64.json','manifest_128.json','reference_128.json'):
    shutil.copyfile(s/i,i)
Path('id1.txt').write_text('mtbench/0\n')
Path('packs').mkdir()
for p in (s/'packs').iterdir():
    if p.is_dir():
        (Path('packs')/p.name).symlink_to(p,target_is_directory=True)
Path('code-base.sha256').write_bytes(sha.read_bytes())

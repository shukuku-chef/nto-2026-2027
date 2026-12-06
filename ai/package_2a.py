"""Build and verify the selected stage A offline package from the local recipe."""
import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from zipfile import ZIP_DEFLATED,ZipFile,ZipInfo
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--manifest',type=Path,default=root/'selected.json')
parser.add_argument('--dest',type=Path,default=root/'2a'/'selected-offline.zip')
args=parser.parse_args()
cfg=json.loads(args.manifest.read_text())['2a']
files=[root/s for s in ['reproduce.py','validate.py','requirements-colab.txt','2a/requirements-local.txt','2a/requirements-nli.txt','2a/requirements-kaggle.txt']]
files.extend(root/'2a'/s for s in cfg['code'])
entries={p.relative_to(root).as_posix():p for p in files}
for d in cfg['weights']:
    source=root/'2a'/cfg.get('weight_sources',{}).get(d,d)
    if not source.is_dir():raise FileNotFoundError(source)
    for p in source.rglob('*'):
        if p.is_file():entries[(Path('2a')/d/p.relative_to(source)).as_posix()]=p
dest=args.dest;temp=dest.with_suffix('.partial')
with ZipFile(temp,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
    for name,p in sorted(entries.items()):
        info=ZipInfo(name,(2026,1,1,0,0,0));info.compress_type=ZIP_DEFLATED
        with z.open(info,'w') as out,p.open('rb') as inp:copyfileobj(inp,out,1024*1024)
    for name,content in [
        ('selected.json',json.dumps({'2a':cfg},ensure_ascii=False,indent=2)),
        ('RUN.txt','Поместите исходные train.csv, test.csv и sample_submission.csv в 2a/data.\nИспользуйте зафиксированные версии GPU, NLI и CPU (соответствующие requirements).\nУкажите пути к интерпретаторам через NTO_KAGGLE_PYTHON, NTO_COLAB_PYTHON, NTO_NLI_PYTHON, NTO_CPU_PYTHON.\nЗапуск: python reproduce.py 2a\n')]:
        info=ZipInfo(name,(2026,1,1,0,0,0));info.compress_type=ZIP_DEFLATED;z.writestr(info,content.encode())
with ZipFile(temp) as z:
    if z.testzip() is not None:raise ValueError('Invalid zip')
size=temp.stat().st_size
if size>200000000:raise ValueError(f'Archive exceeds the case limit: {size}')
temp.replace(dest)
with dest.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
print(dest.name,size,digest)

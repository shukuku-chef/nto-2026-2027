"""Verify downloaded training checkpoints against the private compute node's manifest."""
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import tempfile
root=Path(__file__).resolve().parent
downloads=Path.home()/'Загрузки';dest=root/'trained-strict';dest.mkdir(exist_ok=True)
manifest_files=list(downloads.glob('strict-hashes*.json'))
if not manifest_files:print(json.dumps({'verified':[],'missing_manifest':True}));raise SystemExit
manifest=json.loads(max(manifest_files,key=lambda p:p.stat().st_mtime_ns).read_text())
record=dest/'verified.json'
verified=json.loads(record.read_text()) if record.exists() else {}
missing=[]
for name,info in manifest.items():
    if not re.fullmatch(r'(?:compact-bert|modern)-fold-[012]-epoch-[45]\.safetensors',name):raise ValueError('Unexpected checkpoint')
    target=dest/name
    if target.is_file() and verified.get(name)==info:continue
    candidate=target if target.is_file() else downloads/('strict-a-'+name)
    if not candidate.is_file():missing.append(name);continue
    if candidate.stat().st_size!=info['bytes']:raise ValueError('Partial checkpoint: '+name)
    with candidate.open('rb') as handle:digest=hashlib.file_digest(handle,'sha256').hexdigest()
    if digest!=info['sha256']:raise ValueError('Digest mismatch: '+name)
    if not target.is_file():
        try:os.link(candidate,target)
        except OSError:
            temp=target.with_suffix('.partial');shutil.copyfile(candidate,temp);temp.replace(target)
    verified[name]=info
with tempfile.NamedTemporaryFile(dir=dest,mode='w',delete=False) as f:
    json.dump(verified,f,indent=2,sort_keys=True);tmp=Path(f.name)
tmp.replace(record)
print(json.dumps({'verified':sorted(verified),'pending':missing}))

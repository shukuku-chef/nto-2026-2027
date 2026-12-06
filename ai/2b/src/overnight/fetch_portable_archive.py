"""Keep a local copy of the exact archive from the private T4 run."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import zipfile

root=Path(__file__).resolve().parent
result=root/'kaggle/portable-output'
manifest=result/'portable-package.json'
if not manifest.exists():raise SystemExit('Cloud archive was not produced; see portable-cold-error.txt.')
report=json.loads(manifest.read_text())
assert report['bytes']<=2_000_000_000
dest=root/'deploy'
target=dest/'2b-portable-final.zip'
def matches(p):
    if not p.exists() or p.stat().st_size!=report['bytes']:return False
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()==report['sha256']
if not matches(target):
    import os
    local=dest/'2b-archive-nf4.zip'
    if matches(local):
        os.link(local,target)
    else:
        if shutil.disk_usage(dest).free < report['bytes']+100_000_000:
            raise SystemExit('Insufficient local space for a second complete archive; verified cloud archive is available.')
        subprocess.run(['kaggle','kernels','output','shukuku/nto-2b-portable-archive-evaluation','-p',str(dest),
                        '--force','--file-pattern',r'^2b-portable-final\.zip$'],check=True)
assert matches(target)
with zipfile.ZipFile(target) as z:assert z.testzip() is None
print(target,report['bytes'],report['sha256'])

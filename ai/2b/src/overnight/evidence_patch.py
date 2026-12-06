"""Small update to the predictor, sharing the verified archive's weights."""
from pathlib import Path
import hashlib
import json
from zipfile import ZipFile, ZIP_DEFLATED

root=Path(__file__).resolve().parent
manifest=json.loads((root/'kaggle/portable-output/portable-package.json').read_text())
target=root/'deploy/2b-three-source-code.zip'
files={'predict.py':'predict_full.py','code/overnight/support.py':'support.py','code/overnight/evidence_rank.py':'evidence_rank.py'}
with ZipFile(target,'w',ZIP_DEFLATED) as z:
    for dest,source in files.items():
        content=(root/source).read_bytes()
        compile(content,source,'exec')
        z.writestr(dest,content)
    info={'parent_sha256':manifest['sha256'],'flags':[*manifest['flags'],'--view-evidence','--metric-weights'],
          'files':{d:hashlib.sha256((root/s).read_bytes()).hexdigest() for d,s in files.items()}}
    z.writestr('evidence-update.json',json.dumps(info,indent=2))
assert target.stat().st_size+manifest['bytes']<2_000_000_000
with ZipFile(target) as z:assert z.testzip() is None
print(target, target.stat().st_size)

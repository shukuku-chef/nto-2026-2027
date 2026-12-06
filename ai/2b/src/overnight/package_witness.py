"""Small update to the existing 2B bundle for the arithmetic-witness reader."""
from pathlib import Path
import hashlib
import json
import zipfile
import pandas as pd

root=Path(__file__).resolve().parent
deploy=root/'deploy'
base=json.loads((deploy/'full-package.json').read_text())
out=deploy/'2b-witness-update.zip'
oof=pd.read_csv(root/'witness-model-oof.csv',dtype=str)
train=pd.read_csv(root/'data/train.csv',dtype=str)
assert oof.qid.is_unique and set(oof.qid)==set(train.qid)
files={
    'predict.py':root/'predict_full.py',
    'code/overnight/train_judge.py':root/'kaggle/witness-judge/train_witness.py',
    'code/overnight/make_witness_inputs.py':root/'make_witness_inputs.py',
    'code/overnight/explanations.py':root/'explanations.py',
    'training/reference/2b/overnight/judge-oof.csv':root/'witness-model-oof.csv',
}
for p in (root/'kaggle/witness-output/judge-adapter').glob('adapter*'):
    files['models/judge-adapter/'+p.name]=p
manifest={'base_sha256':base['sha256'],'flags':['--judge','--language','--rank-docs'],
          'files':{n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in files.items()}}
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for n,p in files.items():z.write(p,n)
    z.writestr('witness-reader.json',json.dumps(manifest,indent=2))
with zipfile.ZipFile(deploy/base['archive']) as original,zipfile.ZipFile(out) as delta:
    assert delta.testzip() is None
    # Size of the combined ZIP, with replaced compressed members taken from the update.
    members={i.filename:i for i in [*original.infolist(),*delta.infolist()]}
    size=sum(i.compress_size+76+2*len(i.filename.encode())+2*len(i.extra)+len(i.comment) for i in members.values())+22
assert size<2_000_000_000,size
print(out.name,out.stat().st_size,'estimated merged bytes',size)

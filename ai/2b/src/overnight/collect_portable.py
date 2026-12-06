"""Validate the separate cloud run and compare it with completed local questions."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import pandas as pd
from compare import read

root=Path(__file__).resolve().parent
result=root/'kaggle/portable-output'
metrics=json.loads((result/'portable-metrics.json').read_text())
for name in metrics:
    dest='kaggle-'+name
    for end in ('-oof.csv','.csv'):shutil.copyfile(result/(name+end),root/(dest+end))
    subprocess.run([sys.executable,'publish_fixed.py',dest,'4b'],cwd=root,check=True)
    actual=json.loads((root/(dest+'-metrics.json')).read_text())['CV']
    assert abs(actual-metrics[name]['S'])<1e-8
parts=[]
for k in range(4):
    p=root/f'nf4-compact/rich-{k}.jsonl'
    if p.exists() and p.stat().st_size:parts.append(pd.read_json(p,lines=True,dtype=False).set_index('qid'))
if parts:
    local=pd.concat(parts)
    cloud=read(result/'restricted4-oof.csv').loc[local.index]
    report=dict(questions=len(local),answers_equal=int((local.answer==cloud.answer).sum()),
                evidence_equal=int((local.evidence==cloud.evidence).sum()))
    (result/'local-agreement.json').write_text(json.dumps(report,indent=2))
    print(report)

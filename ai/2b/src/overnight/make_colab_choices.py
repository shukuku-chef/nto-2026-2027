"""Export unlabeled answer candidates for the same Colab comparison."""
import gzip
import json
from pathlib import Path

import pandas as pd
from compare import read

root=Path(__file__).resolve().parent
train,test=[read(root/'data'/f'{s}.csv') for s in ('train','test')]
q=pd.concat([train,test])
plan=json.loads((root/'kaggle/reasoning-input/reasoning-input.json').read_text())
listed={r['qid']:set(r['posts']) for r in plan}
out={qid:[] for qid in listed}
with gzip.open(root/'checks/joint-proof-inputs.jsonl.gz','rt',encoding='utf-8') as f:
    for s in f:
        i,a,e,*_=json.loads(s)
        qid=q.index[i]
        if qid not in out:
            continue
        ev=[int(p) for p in e.split() if int(p) in listed[qid]]
        out[qid].append({'answer':a,'posts':ev})
assert set(out)<=set(train.index) and all(2<=len(v)<=12 for v in out.values())
path=root/'colab-teacher-choices.json'
path.write_text(json.dumps(out,ensure_ascii=False))
print(len(out),'questions, mean candidates',round(sum(map(len,out.values()))/len(out),2))

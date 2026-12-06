"""Build a training-only pilot using the same retrieval signals available at inference."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from compare import read

root=Path(__file__).resolve().parent
train=read(root/'data/train.csv')
corpus=pd.read_parquet(root/'data/corpus.parquet',columns=['post_id','date'])
prior=np.load(root.parent/'retrieval-candidates.npz')['idx']
g=read(root/'data/train_groups.csv').loc[train.index,'group']
reader_names=['three-source-metric','grounded-support','cloud-restricted4',
              'cloud-restricted4-v1','cloud-restricted4-v2','timeline','clauses']
readers=[read(root/f'{s}-oof.csv').loc[train.index] for s in reader_names]
intervals=json.loads((root/'linked-intervals.json').read_text())
known_dates=corpus.set_index('post_id').date.astype(str)
rows=[]
filters=[(train.level=='heavy') & (train.answer_format=='number'),
         (train.level=='medium') & train.answer_format.isin(['number','status','choice']),
         (train.level=='heavy') & train.answer_format.isin(['yesno','date'])]
for k,(_,held) in enumerate(GroupKFold(4).split(train,groups=g)):
    rng=np.random.default_rng(42+k)
    positions=[]
    for mask,n in zip(filters,[23,14,7]):
        available=held[mask.iloc[held]]
        positions.append(rng.permutation(available)[:n].tolist())
    for _,i in sorted((slot+j*3,i) for slot,inds in enumerate(positions) for j,i in enumerate(inds)):
        row=train.iloc[i]
        qid=row.name
        votes=[r.evidence.iat[i].split() for r in readers]
        lists=[int(p) for ls in votes[:2] for p in ls[:4]]
        for rec in list(intervals.get(qid,{}).values())[:2]:
            lists.extend(rec[1:])
        lists.extend(int(p) for j in range(3) for ls in votes[2:] for p in ls[j:j+1])
        lists.extend(int(corpus.post_id.iat[x]) for x in prior[i] if x>=0)
        pool=[p for p in dict.fromkeys(lists) if known_dates.at[p]<=row.asked_at][:14]
        rows.append(dict(qid=qid,posts=pool))
# Round robin across holdout folds so the first few rows include distinct groups.
folds=[rows[k:k+44] for k in range(0,len(rows),44)]
if all(len(z)==44 for z in folds):
    rows=[row for i in range(44) for fold in folds for row in fold[i:i+1]]
path=root/'kaggle/reasoning-input/reasoning-input.json'
assert len({r['qid'] for r in rows})==len(rows)
path.write_text(json.dumps(rows,ensure_ascii=False))
print('Training pilot',len(rows),'questions')

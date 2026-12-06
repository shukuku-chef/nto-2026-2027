"""Build the specialist's document lists before training or scoring any answers."""
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
from compare import read

root=Path(__file__).resolve().parent
train,test=[read(root/'data'/f'{s}.csv') for s in ('train','test')]
questions=pd.concat([train,test])
base=pd.concat([read(root/f'three-source-metric{s}.csv') for s in ('-oof','')]).loc[questions.index]
targets=json.loads((root/'program-targets-train.json').read_text())
raw=np.load(root.parent/'retrieval-candidates.npz')['idx']
locs={o['qid']:o['scores'] for o in map(json.loads,(root/'checks/event-locations.jsonl').read_text().splitlines())}
posts=pd.read_parquet(root/'data/corpus.parquet',columns=['date','post_id'])
dates=posts.set_index('post_id').date.astype(str)
units={'дней','месяцев','полных месяцев','лет','год'}
patterns=r'сколько раз|во сколько раз|на сколько|насколько|в сумме|суммарн|разниц'

result={}
counts={'train rows':0,'test rows':0,'checked program':0,'all sources in shortlist':0}
for i,row in enumerate(questions.itertuples()):
    if row.answer_format!='number' or (row.unit not in units and not re.search(patterns,row.question.lower())):
        continue
    qid=row.Index
    left,right=[sorted(d,key=d.get,reverse=True)[:5] for d in locs.get(qid,[{},{}])]
    first=list(map(int,base.evidence.iat[i].split()))
    rank=[int(posts.post_id.iat[pos]) for pos in raw[i] if pos>=0 and str(posts.date.iat[pos])<=row.asked_at]
    joint=list(dict.fromkeys([*first[:3],*map(int,left[:3]),*map(int,right[:3]),*first[3:],*rank]))[:10]
    assert all(dates.at[p]<=row.asked_at for p in joint)
    result[qid]=joint
    counts['train rows' if qid in train.index else 'test rows']+=1
    if qid in targets:
        counts['checked program']+=1
        counts['all sources in shortlist']+=any(set(r['posts'])<=set(joint) for r in targets[qid])
assert set(targets)<=set(train.index)
(root/'kaggle/program-input/program-context.json').write_text(json.dumps(result))
(root/'kaggle/program-input/program-targets-train.json').write_text(json.dumps(targets))
print(counts)

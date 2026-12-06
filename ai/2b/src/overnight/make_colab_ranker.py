"""Pack a supervised fold and its unlabeled validation candidates for Colab."""
import gzip
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from sklearn.model_selection import GroupKFold

from compare import read, score

root=Path(__file__).resolve().parent
train=read(root/'data/train.csv')
groups=read(root/'data/train_groups.csv').loc[train.index,'group']
gold=score.load_gold([str(root/'data/train.csv')])
fit,held=next(GroupKFold(4).split(train,groups=groups))
assert set(groups.iloc[fit]).isdisjoint(groups.iloc[held])
fitting=set(fit)
rows=[]
for r in train.itertuples():
    row={'qid':r.Index,'question':r.question,'asked_at':r.asked_at,'unit':r.unit,
         'format':r.answer_format,'options':r.options,'candidates':[]}
    rows.append(row)
with gzip.open(root/'checks/joint-proof-inputs.jsonl.gz','rt',encoding='utf-8') as f:
    for s in f:
        i,a,ev,_,ctx,features=json.loads(s)
        if i>=len(rows):
            break
        item={'answer':a,'evidence':ev,'passages':ctx}
        if i in fitting:
            item['utility']=score.score_item(gold[i],{'answer':a,'evidence':ev.split()})['s']
            rows[i]['weight']=float(np.sqrt(gold[i]['_w']))
        rows[i]['candidates'].append(item)
training=[rows[i] for i in fit if len(set(v['utility'] for v in rows[i]['candidates']))>1]
valid=[rows[i] for i in held]
assert all('weight' not in row and all('utility' not in v for v in row['candidates']) for row in valid)
with ZipFile('/tmp/nto2b-train-ranker.zip','w',ZIP_DEFLATED) as z:
    z.write(root/'colab_train_ranker.py','train_ranker.py')
    for partition,records in [('fit',training),('held',valid)]:
        z.writestr(partition+'.json',json.dumps(records,ensure_ascii=False))
print('Fit',len(training),'held',len(valid))

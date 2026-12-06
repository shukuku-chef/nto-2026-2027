"""Estimate the expected official score and abstain only below the fixed skip payoff."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from compare import read, score

root=Path(__file__).resolve().parent
train,test=[read(root/'data'/f'{s}.csv') for s in ('train','test')]
q=pd.concat([train,test])
base=sys.argv[1]
def frame(n):
    return pd.concat([read(root/f'{n}{s}.csv') for s in ('-oof','')]).loc[q.index]
pred=frame(base)
sources=[frame(n) for n in ('cloud-restricted4','cloud-restricted4-v1','cloud-restricted4-v2','grounded','witness','program','quantities')]
confs=[json.loads((root/f'cloud-restricted4{v}-confidence.json').read_text()) for v in ('','-v1','-v2')]
dates=pd.read_parquet(root/'data/corpus.parquet',columns=['date','post_id']).set_index('post_id').date
vec=np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
ix=pd.Index(dates.index)
xs=[]
for i,row in enumerate(q.itertuples()):
    p=pred.loc[row.Index]
    docs=list(map(int,p.evidence.split()))
    pos=ix.get_indexer(docs)
    other=[(r.evidence.iat[i].split(),r.answer.iat[i]) for r in sources]
    flags=[score.correct(score.norm(a,row.answer_format)[0],score.norm(p.answer,row.answer_format)[0],row.answer_format) for _,a in other]
    ev=set(p.evidence.split()[:3])
    overlap=[len(ev&set(d[:3])) for d,_ in other]
    sim=vec[len(q)+pos]@vec[i]
    age=[(pd.Timestamp(row.asked_at)-pd.Timestamp(dates.at[j])).days for j in docs]
    features=[*(row.answer_format==s for s in ('number','date','choice','status','yesno')),
        p.answer in score.SPECIAL, row.unit in ('дней','месяцев','полных месяцев'), len(row.question),len(docs),
        *flags,sum(flags[:3]),*overlap,np.mean(overlap),np.max(sim,initial=0),sim[0] if len(sim) else 0,
        np.mean(sim) if len(sim) else 0,np.log1p(min(age,default=2000)), np.log1p(max(age,default=2000))]
    for j,c in enumerate(confs):
        values=c[row.Index]
        features.extend([values['confidence'],values['margin'],values['confidence']*flags[j]])
    xs.append(features)
xs=np.array(xs)
items=score.load_gold([str(root/'data/train.csv')])
y=np.array([score.score_item(r,dict(answer=pred.at[r['id'],'answer'],evidence=pred.at[r['id'],'evidence'].split()))['s'] for r in items])
groups=read(root/'data/train_groups.csv').loc[train.index,'group']
folds=[*GroupKFold(4).split(train,groups=groups),(np.arange(len(train)),np.arange(len(train),len(q)))]
out=pred.copy()
expect=np.zeros(len(q))
for fit,held in folds:
    scale=StandardScaler().fit(xs[fit])
    linear=Ridge(alpha=60).fit(scale.transform(xs[fit]),y[fit])
    nonlinear=HistGradientBoostingRegressor(max_iter=150,max_leaf_nodes=7,min_samples_leaf=22,
        l2_regularization=7,random_state=42).fit(xs[fit],y[fit])
    expect[held]=.55*nonlinear.predict(xs[held])+.45*linear.predict(scale.transform(xs[held]))
    out.loc[q.index[held[expect[held]<-.175]],['answer','evidence']]=['skip','']
for s,subset in [('-oof',train),('',test)]:
    out.loc[subset.index].to_csv(root/f'{base}-skip{s}.csv')
print('held/test skipped:',(expect[:len(train)]<-.175).sum(),(expect[len(train):]<-.175).sum())

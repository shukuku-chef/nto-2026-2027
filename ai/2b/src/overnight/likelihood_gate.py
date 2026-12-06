"""When two answers differ, estimate the gain from replacing the existing answer."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from compare import score,read

root=Path(__file__).resolve().parent
train,test=[read(root/'data'/f'{s}.csv') for s in ('train','test')]
q=pd.concat([train,test])
def table(n):
    return pd.concat([read(root/(n+s+'.csv')) for s in ('-oof','')]).loc[q.index]
base=table('three-source-metric')
other=table('complete-answer-choice')
experts=[table(n) for n in ('cloud-restricted4','cloud-restricted4-v1','cloud-restricted4-v2','grounded','witness','program','quantities')]
likelihood=json.loads((root/'complete-answer-scores.json').read_text())
gold=score.load_gold([str(root/'data/train.csv')])
groups=read(root/'data/train_groups.csv').loc[train.index,'group']
def equal(a,b,fmt):
    return score.correct(score.norm(a,fmt)[0],score.norm(b,fmt)[0],fmt)

cache={}
for i,r in enumerate(q.itertuples()):
    old=base.answer.iat[i]
    ev=base.evidence.iat[i].split()
    rec=likelihood[r.Index]
    values=dict(zip(rec['options'],rec['logits']))
    greedy=max(values,key=values.get)
    cands=list(dict.fromkeys([other.answer.iat[i],greedy]))
    xx=[];yy=[];options=[]
    for a in cands:
        if equal(a,old,r.answer_format):continue
        def lp(v):
            return max([p for ans,p in values.items() if equal(ans,v,r.answer_format)],default=-15.)
        votes=[float(equal(a,t.answer.iat[i],r.answer_format))-float(equal(old,t.answer.iat[i],r.answer_format)) for t in experts]
        feats=[lp(a)-lp(old),lp(a),lp(old),a==greedy,a==other.answer.iat[i],
            *votes,sum(votes[:3]),sum(votes[3:]),a in score.SPECIAL,old in score.SPECIAL,
            *(r.answer_format==s for s in ('date','number','yesno','status','choice')),r.unit in ('дней','месяцев','полных месяцев')]
        xx.append(feats);options.append(a)
        if i<len(train):
            util=lambda ans:score.score_item(gold[i],{'answer':ans,'evidence':ev})['s']
            yy.append(util(a)-util(old))
    if options:cache[i]=(options,np.array(xx),np.array(yy))

out=base.copy()
folds=[*GroupKFold(4).split(train,groups=groups),(np.arange(len(train)),np.arange(len(train),len(q)))]
for fit,held in folds:
    ids=[i for i in fit if i in cache];x=np.vstack([cache[i][1] for i in ids]);y=np.concatenate([cache[i][2] for i in ids])
    weights=np.concatenate([np.full(len(cache[i][0]),np.sqrt(gold[i]['_w'])/len(cache[i][0])) for i in ids])
    scale=StandardScaler().fit(x)
    model=Ridge(alpha=60).fit(scale.transform(x),y,sample_weight=weights/weights.mean())
    for i in held:
        if i not in cache:continue
        opts,features,_=cache[i]
        pred=model.predict(scale.transform(features));j=int(pred.argmax())
        if pred[j]>.05:out.at[q.index[i],'answer']=opts[j]
for part,s in [(train,'-oof'),(test,'')]:
    out.loc[part.index].to_csv(root/f'likelihood-gate{s}.csv')

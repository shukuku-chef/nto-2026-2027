"""Combine calendar and reader estimates with a small regularized model."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from compare import score, read

root=Path(__file__).resolve().parent
train,test=[read(root/'data'/f'{s}.csv') for s in ('train','test')]
q=pd.concat([train,test])
base=pd.concat([read(root/f'three-reads-final{s}.csv') for s in ('-oof','')])
sources=[json.loads((root/n).read_text()) for n in ('interval-proposals.json','linked-intervals.json','duration-posterior.json')]
readers=[pd.concat([read(root/f'cloud-restricted4{v}{s}.csv') for s in ('-oof','')]) for v in ('','-v1','-v2')]
groups=read(root/'data/train_groups.csv').loc[train.index,'group']

def equal(a,b):
    return score.correct(score.norm(a,'number')[0],score.norm(b,'number')[0],'number')

def make(qid):
    tables=[t[qid] for t in sources]
    old=base.at[qid,'answer']
    votes=[r.at[qid,'answer'] for r in readers]
    options=list(dict.fromkeys([old,*votes,*(s for t in tables for s in t)]))
    rows=[];docs=[]
    for val in options:
        matches=sum(equal(val,v) for v in votes)
        vals=[float(equal(val,old)), matches/3, matches==3, q.at[qid,'unit']=='дней']
        evidence=[]
        for t in tables:
            order=list(t)
            ix=next((k for k,s in enumerate(order) if equal(val,s)),None)
            if ix is None:
                vals.extend([0,0]);continue
            rec=t[order[ix]]
            vals.extend([1/(1+ix),1-ix/len(order)])
            evidence.append((ix,rec[1:]))
        vals.extend([sum(v>0 for v in vals[4::2])/3, max(vals[4::2])])
        rows.append(vals)
        docs.append(min(evidence,key=lambda x:x[0])[1] if evidence else [])
    return options,np.array(rows,dtype=float),docs

cache={qid:make(qid) for qid in sources[0]}
folds=[*GroupKFold(4).split(train,groups=groups),(np.arange(len(train)),np.arange(len(train),len(q)))]
out=base.copy()
for fit,held in folds:
    xx=[];yy=[];ww=[]
    for qid in train.index[fit]:
        if qid not in cache:continue
        opts,x,_=cache[qid]
        correct=np.array([equal(a,train.at[qid,'answer']) for a in opts])
        if not np.any(correct):continue
        # Each question has the same influence, even if several answers fall within the official tolerance.
        xx.append(x);yy.extend(correct)
        ww.extend(np.where(correct,1/correct.sum(),1/max(1,sum(~correct))))
    scaler=StandardScaler().fit(np.vstack(xx))
    model=LogisticRegression(C=.25,max_iter=500,random_state=42)
    model.fit(scaler.transform(np.vstack(xx)),yy,sample_weight=ww)
    for qid in q.index[held]:
        if qid not in cache:continue
        opts,x,docs=cache[qid]
        best=int(model.decision_function(scaler.transform(x)).argmax())
        if best==0:continue
        out.at[qid,'answer']=opts[best]
        ids=[*map(str,docs[best]),*out.at[qid,'evidence'].split()]
        out.at[qid,'evidence']=' '.join(list(dict.fromkeys(ids))[:5])
for frame,suffix in [(train,'-oof'),(test,'')]:
    out.loc[frame.index].to_csv(root/f'duration-consensus{suffix}.csv')

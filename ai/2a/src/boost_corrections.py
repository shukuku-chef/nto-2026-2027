"""Cross-fit shallow Newton trees to residual errors of a joint post-level verifier."""
import argparse
from difflib import SequenceMatcher
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeRegressor

root=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('baseline');p.add_argument('experts',nargs='+');p.add_argument('--output',required=True)
a=p.parse_args()
tr,te,sample=[pd.read_csv(root/'data'/f'{n}.csv') for n in ('train','test','sample_submission')]
frame=pd.concat([tr,te],ignore_index=True)
classes=np.array(['contradicted','not_stated','supported'])
target=pd.Categorical(tr.label,categories=classes).codes
def read(name):
    with np.load(root/f'{name}-probs.npz') as z:
        result=np.vstack((z['train'],z['test'])).clip(1e-8)
    return result/result.sum(1,keepdims=True)
base=read(a.baseline);models=np.stack([read(n) for n in a.experts],axis=1)
def evidence(prob):
    return np.stack((np.log(prob[...,2]/prob[...,0]),np.log((prob[...,0]+prob[...,2])/prob[...,1])),axis=-1)
odds=evidence(models)
summary=np.column_stack((evidence(base),odds.reshape(len(frame),-1),np.ptp(odds,axis=1),
    np.std(odds,axis=1),models.max(2).min(1),models.max(2).mean(1),base.max(1),
    np.stack([(models.argmax(2)==i).mean(1) for i in range(3)],axis=1)))
features=[None]*len(frame)
def terms(s):
    return re.findall(r'⟦[^⟧]+⟧|[а-яёa-z]+|\d+',s.casefold().replace('ё','е'))
def source_overlap(words,s):
    nonempty=bool(words)
    present=[w[:5] in s for w in words]
    return [len(words),np.mean(present) if nonempty else 0,int(nonempty and all(present)),int(any(w.isdecimal() for w in words))]
for doc,g in frame.groupby('text',sort=False):
    s={w[:5] for w in terms(doc)}
    records={i:terms(c) for i,c in g.claim.items()}
    for i,c in records.items():
        j=max((k for k in records if k!=i),key=lambda k:SequenceMatcher(None,c,records[k],autojunk=False).ratio(),default=i)
        seq=SequenceMatcher(None,c,records[j],autojunk=False)
        changes=[(l,h,u,v) for tag,l,h,u,v in seq.get_opcodes() if tag!='equal']
        left=[w for l,h,u,v in changes for w in c[l:h]]
        right=[w for l,h,u,v in changes for w in records[j][u:v]]
        aux=[len(doc),len(g),len(c),0 if j==i else seq.ratio(),len(changes),*source_overlap(left,s),*source_overlap(right,s)]
        features[i]=np.r_[summary[i],summary[j],summary[i]-summary[j],aux]
x=np.asarray(features,dtype='f')
n=len(tr);prior=np.log(base);onehot=np.eye(3)[target]
def fit_predict(fit,idx):
    fit_out=prior[fit].copy();eval_out=prior[idx].copy()
    for epoch in range(54):
        p=softmax(fit_out,axis=1)
        grad=onehot[fit]-p
        hess=(p*(1-p)).clip(.012)
        fit_step=np.zeros_like(fit_out);eval_step=np.zeros_like(eval_out)
        for k in range(3):
            tree=DecisionTreeRegressor(max_depth=2,min_samples_leaf=65,random_state=1042+epoch*3+k)
            tree.fit(x[fit],grad[:,k]/hess[:,k],sample_weight=hess[:,k])
            leaf=tree.apply(x[fit]);size=tree.tree_.node_count
            num=np.bincount(leaf,weights=grad[:,k],minlength=size)
            den=np.bincount(leaf,weights=hess[:,k],minlength=size)
            update=(num/(den+8)).clip(-1.5,1.5)
            fit_step[:,k]=update[leaf]
            eval_step[:,k]=update[tree.apply(x[idx])]
        fit_out+=.055*(fit_step-fit_step.mean(1,keepdims=True))
        eval_out+=.055*(eval_step-eval_step.mean(1,keepdims=True))
    return softmax(eval_out,axis=1)
oof=np.empty_like(base[:n]);tests=[]
for fold,(fit,held) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=763).split(tr,target,tr.text)):
    q=fit_predict(fit,np.r_[held,np.arange(n,len(frame))]);oof[held]=q[:len(held)];tests.append(q[len(held):])
    print('correction fold',fold,'F1',f1_score(target[held],oof[held].argmax(1),average='macro'),flush=True)
pred=np.mean(tests,axis=0)
np.savez(root/f'{a.output}-probs.npz',train=oof,test=pred)
print('grouped OOF',100*f1_score(target,oof.argmax(1),average='macro'))
te[['id']].assign(label=classes[pred.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/f'{a.output}.csv',index=False)

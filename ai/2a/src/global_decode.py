"""Exact post-level inference with learned label-count and claim-pair distributions."""
import argparse
from collections import Counter
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import product
from math import lgamma
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from relation import words,overlap,originals

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--base',default='bertmix-meta-frozen')
parser.add_argument('--output',default='global')
args=parser.parse_args()
tr,te,sample=[pd.read_csv(root/'data'/f'{k}.csv') for k in ('train','test','sample_submission')]
df=pd.concat([tr,te],ignore_index=True)
classes=np.array(['contradicted','not_stated','supported'])
y=pd.Categorical(tr.label,categories=classes).codes.astype(int)
n=len(tr)
obj=np.load(root/f'{args.base}-probs.npz');unary=np.log(np.vstack([obj['train'],obj['test']]).clip(1e-8))
docs=[g.index.to_numpy() for _,g in df.groupby('text',sort=False)]
def one(a,b,source):
    match=SequenceMatcher(None,a,b,autojunk=False)
    changed=[];other=[];shared=[];edits=[]
    for op,i,j,k,l in match.get_opcodes():
        if op=='equal':shared.extend(a[i:j])
        else:
            changed.extend(a[i:j]);other.extend(b[k:l]);edits.append(op)
    left=np.array(overlap(changed,source));right=np.array(overlap(other,source))
    stem_a={w[:5] for w in a};stem_b={w[:5] for w in b}
    return [match.ratio(),len(stem_a&stem_b)/max(1,len(stem_a|stem_b)),len(a),len(b),len(changed),len(other),
            *[edits.count(k) for k in ['replace','insert','delete']],*left,*right,*(left-right),
            *originals(changed,source),*originals(other,source),*overlap(shared,source)]
all_features=[];edge_docs=[];edge_records=[]
for d,inds in enumerate(docs):
    source=words(df.text.iloc[inds[0]])
    claims=[words(df.claim.iloc[i]) for i in inds]
    edges=[]
    for i,j in product(range(len(inds)),repeat=2):
        if i==j:continue
        features=one(claims[i],claims[j],source)
        edges.append((i,j,len(all_features)))
        all_features.append([len(inds),*features]);edge_docs.append(d)
    edge_records.append(edges)
x=np.asarray(all_features);edge_docs=np.asarray(edge_docs)
pairs=np.full(len(x),-1)
for d,inds in enumerate(docs):
    if inds[0]<n:
        for i,j,e in edge_records[d]:pairs[e]=3*y[inds[i]]+y[inds[j]]
@lru_cache(None)
def assignments(m):
    a=np.array(list(product(range(3),repeat=m)),dtype=int)
    counts=np.stack([(a==k).sum(1) for k in range(3)],axis=1)
    return a,counts
def collect(fit,target,outputs):
    fit_docs=[k for k,ix in enumerate(docs) if ix[0] in fit]
    target_docs=[k for k,ix in enumerate(docs) if ix[0] in target]
    fit_edge=np.isin(edge_docs,fit_docs);eval_edge=np.flatnonzero(np.isin(edge_docs,target_docs))
    joint=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=12,min_samples_leaf=40,l2_regularization=6,random_state=42)
    joint.fit(x[fit_edge],pairs[fit_edge])
    probs=np.zeros((len(x),9))
    probs[np.ix_(eval_edge,joint.classes_)]=joint.predict_proba(x[eval_edge])
    hist=Counter()
    label_sum=Counter()
    for k in fit_docs:
        ix=docs[k];c=tuple(np.bincount(y[ix],minlength=3));hist[len(ix),c]+=1
        for t in y[ix]:label_sum[len(ix),t]+=1
    for k in target_docs:
        ix=docs[k];m=len(ix)
        if m>8:
            outputs[k]=None
            continue
        a,counts=assignments(m)
        single=unary[ix][np.arange(m),a].sum(1)
        count_keys,groups=np.unique(counts,axis=0,return_inverse=True)
        # Smoothed count prior divided by the iid count likelihood already implied by unaries.
        marg=np.array([label_sum[m,t]+1 for t in range(3)],float);marg/=marg.sum()
        prob=np.array([np.exp(lgamma(m+1)-sum(lgamma(v+1) for v in c)+np.dot(c,np.log(marg))) for c in count_keys])
        freq=np.array([hist[m,tuple(c)] for c in count_keys])
        prior=np.log((freq+5*prob)/(max(freq.sum(),0)+5))-np.log(prob)
        joint_score=np.zeros(len(a));directed={(i,j):e for i,j,e in edge_records[k]}
        for i in range(m):
            for j in range(i):
                e,b=directed[i,j],directed[j,i]
                p=(probs[e].reshape(3,3)+probs[b].reshape(3,3).T)/2
                p=p.clip(1e-6);p/=p.sum()
                interaction=np.log(p/(p.sum(0)[None,:]*p.sum(1)[:,None]))
                joint_score+=interaction[a[:,i],a[:,j]]
        outputs[k]=(single,prior[groups],joint_score)
folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=13).split(tr,y,tr.text))
cache={}
for fit,held in folds:collect(set(fit),set(held),cache)
collect(set(range(n)),set(range(n,len(df))),cache)
options=list(product([0,.25,.5,.8,1.2],[0,.2,.45,.75]))
predictions=np.zeros((len(options),len(df),3))
for d,ix in enumerate(docs):
    if cache[d] is None:
        predictions[:,ix]=softmax(unary[ix],axis=1);continue
    a,_=assignments(len(ix));u,c,e=cache[d]
    for k,(w,h) in enumerate(options):
        mass=softmax(u+w*c+h*e)
        for i,j in enumerate(ix):predictions[k,j]=np.bincount(a[:,i],weights=mass,minlength=3)
oof=np.zeros((n,3));choices=[]
for fit,held in folds:
    scores=[f1_score(y[fit],p[fit].argmax(1),average='macro') for p in predictions]
    k=int(np.argmax(scores));oof[held]=predictions[k,held];choices.append(k)
test=predictions[choices,n:].mean(0)
print('count/pair strengths per fold',[options[k] for k in choices],'group OOF',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)
np.savez(root/f'{args.output}-probs.npz',train=oof,test=test)
te[['id']].assign(label=classes[test.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/f'{args.output}.csv',index=False)

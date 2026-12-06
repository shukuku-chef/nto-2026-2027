"""Sum-product decoding on a maximum-similarity tree of claims for one post."""
from pathlib import Path
from difflib import SequenceMatcher
import argparse
import numpy as np
import pandas as pd
from scipy.special import softmax,logsumexp
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--model',default='contextual')
args=parser.parse_args()
train,test,sample=[pd.read_csv(root/'data'/f'{n}.csv') for n in ('train','test','sample_submission')]
df=pd.concat([train,test],ignore_index=True)
enc=LabelEncoder();y=enc.fit_transform(train.label)
src=np.load(root/f'{args.model}-scores.npz')
w=src['weights']
def unary(p):
    return (w*np.log(p[0]+1e-9)+(1-w)*np.log(p[1]+1e-9))
logp=np.vstack([unary(src['oof']),unary(src['test'])])
cuts=[.15,.25,.35,.45,.55,.65,.75,.85,.93,.98]
def make_tree(g):
    ix=g.index.to_numpy(); m=len(ix); parent=list(range(m))
    def find(i):
        while i!=parent[i]:i=parent[i]
        return i
    c=[s.lower().split() for s in g.claim];edges=[]
    for i in range(m):
        for j in range(i):
            sim=SequenceMatcher(None,c[i],c[j],autojunk=False).ratio()
            edges.append((sim,i,j))
    adj=[[] for _ in range(m)]
    for sim,i,j in sorted(edges,reverse=True):
        a,b=find(i),find(j)
        if a==b:continue
        parent[a]=b
        k=np.searchsorted(cuts,sim)
        adj[i].append((j,k));adj[j].append((i,k))
    return ix,adj
trees=[make_tree(g) for _,g in df.groupby('text',sort=False)]
def fit(indices):
    counts=np.full((len(cuts)+1,3,3),1.)
    for ix,adj in trees:
        if ix[0] not in indices:continue
        for i,edges in enumerate(adj):
            for j,k in edges:counts[k,y[ix[i]],y[ix[j]]]+=1
    p=counts/counts.sum((1,2),keepdims=True)
    return np.log(p/(p.sum(1,keepdims=True)*p.sum(2,keepdims=True)))
def infer(indices,table,alpha):
    out=logp.copy()
    for ix,adj in trees:
        if ix[0] not in indices:continue
        mem={}
        def msg(i,j,k):
            if (i,j) not in mem:
                val=logp[ix[i]].copy()
                for n,h in adj[i]:
                    if n!=j:val+=msg(n,i,h)
                mem[i,j]=logsumexp(val[:,None]+alpha*table[k],axis=0)
            return mem[i,j]
        for i in range(len(ix)):
            for j,k in adj[i]:out[ix[i]]+=msg(j,i,k)
    return out
alphas=[.25,.5,.75,1,1.3,1.65,2.]
preds=np.zeros((len(alphas),len(y),3))
for tr,va in StratifiedGroupKFold(5,shuffle=True,random_state=42).split(train,y,train.text):
    table=fit(set(tr))
    for k,a in enumerate(alphas):preds[k,va]=infer(set(va),table,a)[va]
scores=[100*f1_score(y,p.argmax(1),average='macro') for p in preds]
print(dict(zip(alphas,scores)))
idx=np.arange(len(y),len(df))
a=alphas[np.argmax(scores)]
pred=infer(set(idx),fit(set(range(len(y)))),a)[idx]
out=test[['id']].assign(label=enc.inverse_transform(pred.argmax(1))).set_index('id').loc[sample.id].reset_index()
assert out.id.is_unique and set(out.id)==set(test.id) and list(out)==list(sample) and out.notna().all().all()
out.to_csv(root/f'{args.model}-tree.csv',index=False)
np.savez(root/f'{args.model}-tree-probs.npz',train=softmax(preds[np.argmax(scores)],axis=1),test=softmax(pred,axis=1))

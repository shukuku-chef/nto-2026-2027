from functools import lru_cache
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.special import logsumexp,softmax
from sklearn.metrics import f1_score
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--base',default='bertmix-meta-frozen')
args=parser.parse_args()
base=np.load(root/f'{args.base}-probs.npz')
unary=np.log(np.concatenate([base['train'],base['test']])+1e-10)
obj=np.load(root/'pair-scores.npz')
edges=obj['edges'];cliques=obj['logits']
cliques-=logsumexp(cliques,axis=(1,2),keepdims=True)
left=logsumexp(cliques,axis=2)
right=logsumexp(cliques,axis=1)
interaction=cliques-left[:,:,None]-right[:,None,:]
adj=[[] for _ in range(len(unary))]
marginal=np.zeros_like(unary)
for k,(i,j) in enumerate(edges):
    adj[i].append((j,k,False));adj[j].append((i,k,True))
    marginal[i]+=left[k];marginal[j]+=right[k]
degree=np.array(list(map(len,adj)))
marginal/=degree.clip(1)[:,None]
def infer(weight,coupling):
    local=unary.copy()
    has=degree>0
    local[has]=(1-weight)*unary[has]+weight*marginal[has]
    if not coupling:return local
    @lru_cache(None)
    def msg(i,j,k,flip):
        m=local[i].copy()
        for n,e,f in adj[i]:
            if n!=j:m+=msg(n,i,e,not f)
        table=interaction[k].T if flip else interaction[k]
        return logsumexp(m[:,None]+coupling*table,axis=0)
    out=local.copy()
    for i,neighbors in enumerate(adj):
        for j,k,f in neighbors:out[i]+=msg(j,i,k,not f)
    return out
train,test,sample=[pd.read_csv(root/'data'/f'{n}.csv') for n in ('train','test','sample_submission')]
classes=np.array(['contradicted','not_stated','supported']);n=len(train)
best=-1
for w in [0,.25,.5,.75,1]:
    for a in [0,.3,.65,1,1.5]:
        p=infer(w,a)
        cv=100*f1_score(train.label,classes[p[:n].argmax(1)],average='macro')
        if cv>best:
            best=cv;best_config=(w,a);best_p=p
print('Selected mix and interaction strength',best_config,'grouped OOF',best,flush=True)
out=test[['id']].assign(label=classes[best_p[n:].argmax(1)]).set_index('id').loc[sample.id].reset_index()
out.to_csv(root/'paired.csv',index=False)
np.savez(root/'paired-probs.npz',train=softmax(best_p[:n],axis=1),test=softmax(best_p[n:],axis=1))

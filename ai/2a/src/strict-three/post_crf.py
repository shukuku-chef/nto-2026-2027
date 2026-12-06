"""Fit a conditional distribution over complete label assignments, enumerating at most 729 per post."""
from argparse import ArgumentParser
from difflib import SequenceMatcher
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from relation import words

root=Path(__file__).resolve().parent
p=ArgumentParser()
p.add_argument('--baseline',default='seeded-align-cf')
p.add_argument('--encoders',nargs='+',default=['align','bert-cf'])
p.add_argument('--output',default='post-crf')
p.add_argument('--matching',action='store_true')
args=p.parse_args()
train,test,sample=[pd.read_csv(root/'data'/f'{x}.csv') for x in ('train','test','sample_submission')]
df=pd.concat([train,test],ignore_index=True)
classes=np.array(['contradicted','not_stated','supported'])
y=pd.Categorical(train.label,categories=classes).codes.astype(int)
def read(name):
    data=np.load(root/f'{name}-probs.npz')
    return np.vstack((data['train'],data['test'])).clip(1e-6)
base=read(args.baseline)
views=[read(k)[:,[1,2,0]] for k in args.encoders]
stats=np.load(root/'relation-scores.npz')
views.extend(np.concatenate([stats['oof'],stats['test']],axis=1))
docs=[v.index.to_numpy() for _,v in df.groupby('text',sort=False)]
@lru_cache(None)
def assignments(n):
    return np.array(list(product(range(3),repeat=n)),dtype=np.int8)
def document(ix):
    states=assignments(len(ix));m=len(ix);num=len(states)
    onehot=np.eye(3,dtype='f')[states]
    features=[]
    def add_unary(prob):
        z=np.log(prob[ix].clip(1e-5))
        z-=z.mean(1,keepdims=True)
        features.append((onehot*z).sum(1))
    add_unary(base)
    for q in views:add_unary(q)
    counts=onehot.sum(1)
    features.extend([counts*(m==k) for k in range(1,7)])
    features.extend([(counts==k).astype('f') for k in (0,1,2)])
    tokens=[words(df.claim[i]) for i in ix]
    post=set(w[:5] for w in words(df.text[ix[0]]))
    pair=np.zeros((num,7,6),dtype='f')
    direction=np.zeros((num,4),dtype='f')
    similarities=np.zeros((m,m),dtype='f')
    categories=np.array([[0,1,2],[1,3,4],[2,4,5]])
    for i in range(m):
        for j in range(i):
            a,b=tokens[i],tokens[j]
            seq=SequenceMatcher(None,a,b,autojunk=False);sim=seq.ratio()
            similarities[i,j]=similarities[j,i]=sim
            left=[];right=[]
            for op,l,h,k,z in seq.get_opcodes():
                if op!='equal':left+=a[l:h];right+=b[k:z]
            ui,uj=states[:,i],states[:,j]
            cat=categories[ui,uj]
            bucket=int(np.searchsorted([.22,.40,.60,.78,.91],sim))
            pair[np.arange(num),bucket,cat]+=1
            pair[np.arange(num),6,cat]+=sim*sim
            orient=((ui==2)&(uj==0)).astype('f')-((ui==0)&(uj==2)).astype('f')
            evidence=lambda ws:sum(w[:5] in post for w in ws)/max(1,len(ws))
            gap=evidence(left)-evidence(right)
            direction[:,0]+=orient*gap
            direction[:,1]+=orient*gap*(sim>.70)
            direction[:,2]+=orient*np.clip(len(left)-len(right),-3,3)/3
            direction[:,3]+=orient*(int(not left)-int(not right))
    features.extend([pair.reshape(num,-1),direction])
    if args.matching:
        from matching_features import matching_features
        features.append(matching_features(states,counts,similarities))
    x=np.column_stack(features).astype('f')
    offset=np.log(base[ix])[np.arange(m),states].sum(1).astype('f')
    gold=int(np.dot(y[ix],3**np.arange(m-1,-1,-1))) if ix[0]<len(train) else -1
    return x,offset,gold
blocks=[document(ix) for ix in docs]
sizes=np.array([len(item[0]) for item in blocks])
starts=np.r_[0,np.cumsum(sizes)[:-1]]
design=np.vstack([item[0] for item in blocks])
offset=np.concatenate([item[1] for item in blocks])
gold=np.array([item[2] for item in blocks])
del blocks
n=len(train);test_docs=np.array([k for k,ix in enumerate(docs) if ix[0]>=n])
def fit_model(fit_docs):
    subset=np.concatenate([np.arange(starts[k],starts[k]+sizes[k]) for k in fit_docs])
    x=design[subset];c=offset[subset]
    lengths=sizes[fit_docs];seg=np.r_[0,np.cumsum(lengths)[:-1]];target=seg+gold[fit_docs]
    empirical=x[target].sum(0,dtype=np.float64)
    ridge=18.
    def objective(w):
        scores=(x@w.astype('f')).astype(np.float64)+c
        maximum=np.maximum.reduceat(scores,seg)
        exp=np.exp(scores-np.repeat(maximum,lengths));sums=np.add.reduceat(exp,seg)
        probs=exp/np.repeat(sums,lengths)
        loss=(maximum+np.log(sums)-scores[target]).sum()+ridge/2*np.dot(w,w)
        grad=x.T@probs.astype('f')-empirical+ridge*w
        return loss,grad
    result=minimize(objective,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':65,'ftol':1e-7})
    return result.x.astype('f')
def infer(w,ids,result):
    for k in ids:
        ix=docs[k];sl=slice(starts[k],starts[k]+sizes[k]);z=softmax(offset[sl]+design[sl]@w)
        states=assignments(len(ix))
        result[ix]=np.column_stack([z@(states==v) for v in range(3)])
oof=np.zeros_like(base);tests=[]
for fit,held in StratifiedGroupKFold(5,shuffle=True,random_state=105).split(train,y,train.text):
    fit_ids=set(fit.tolist());held_ids=set(held.tolist())
    fit_docs=np.array([k for k,ix in enumerate(docs) if ix[0] in fit_ids])
    held_docs=[k for k,ix in enumerate(docs) if ix[0] in held_ids]
    w=fit_model(fit_docs)
    infer(w,held_docs,oof);infer(w,test_docs,oof);tests.append(oof[n:].copy())
    print('split F1',f1_score(y[held],oof[held].argmax(1),average='macro'),flush=True)
pred=np.mean(tests,0)
print('grouped OOF',100*f1_score(y,oof[:n].argmax(1),average='macro'),flush=True)
np.savez(root/f'{args.output}-probs.npz',train=oof[:n],test=pred)
test[['id']].assign(label=classes[pred.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/f'{args.output}.csv',index=False)

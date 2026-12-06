"""Calibrate factuality and polarity separately from changes under source interventions."""
from difflib import SequenceMatcher
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('base')
parser.add_argument('--features',required=True)
parser.add_argument('--original',default='modern-tta-control-probs.npz')
parser.add_argument('--output',required=True)
args=parser.parse_args()
train,test,sample=[pd.read_csv(root/'data'/f'{part}.csv') for part in ('train','test','sample_submission')]
classes=np.array(['contradicted','not_stated','supported'])
y=pd.Categorical(train.label,categories=classes).codes
with np.load(root/f'{args.base}-probs.npz') as z:
    prior=np.vstack((z['train'],z['test'])).clip(1e-7)
control=np.load(root/args.features)
n=len(train)
assert control.shape==(len(prior),20) and np.isfinite(control).all()
empty,deleted,swapped=[control[:,i:i+3].clip(1e-7) for i in (0,3,6)]
with np.load(root/args.original) as raw:
    original=np.vstack([raw['train'],raw['test']]).clip(1e-7)
edited,has_remaining=control[:,-2:].T
# The neural input uses [supported, contradicted, not_stated].
def odds(view):
    return np.log((view[:,0]+view[:,1])/view[:,2]),np.log(view[:,0]/view[:,1])
fo,po=odds(original)
fe,pe=odds(empty)
fd,pd_=odds(deleted)
fs,ps=odds(swapped)
base_fact,base_pol=odds(prior[:,[2,0,1]])
def bounded(*values):
    return np.clip(np.column_stack(values),-6,6)
fact=bounded(fo-fe,(fo-fd)*has_remaining,(fo-fd)*(1-has_remaining),(fs-fo)*edited,fe-base_fact)
pol=bounded(po-pe,(po-pd_)*has_remaining,(po-pd_)*(1-has_remaining),
            (po-ps)*edited,(-ps-base_pol)*edited,pe-base_pol)
# Alternative wording changes the interpretation of a deleted evidence sentence.
frame=pd.concat([train,test],ignore_index=True)
related=np.zeros(len(frame))
for post,group in frame.groupby('text',sort=False):
    tokenized={i:t.lower().split() for i,t in group.claim.items()}
    for i,t in tokenized.items():
        related[i]=max((SequenceMatcher(None,t,other,autojunk=False).ratio()
                        for j,other in tokenized.items() if j!=i),default=0)
# Center the interaction to retain the global effect under ridge shrinkage.
contrast=np.clip((related-.65)/.35,-1,1)[:,None]
fact=np.column_stack((fact,fact*contrast))
pol=np.column_stack((pol,pol*contrast))
def correction(design,offset,labels,fit,held):
    x=design[fit]
    def loss(w):
        score=offset[fit]+x@w
        value=(np.logaddexp(0,score)-labels[fit]*score).sum()+16*(w@w)
        gradient=x.T@(expit(score)-labels[fit])+32*w
        return value,gradient
    opt=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    if not opt.success:raise RuntimeError(opt.message)
    return expit(offset[held]+design[held]@opt.x),opt.x
def fit_predict(fit,held):
    pf,wf=correction(fact,base_fact,y!=1,fit,held)
    pp,wp=correction(pol,base_pol,y==2,fit[y[fit]!=1],held)
    return np.column_stack((pf*(1-pp),1-pf,pf*pp)),[wf.tolist(),wp.tolist()]
out=np.empty_like(prior)
for fit,held in StratifiedGroupKFold(5,shuffle=True,random_state=171).split(train,y,train.text):
    out[held],_=fit_predict(fit,held)
out[n:],weights=fit_predict(np.arange(n),np.arange(n,len(prior)))
print('OOF macro-F1',100*f1_score(y,out[:n].argmax(1),average='macro'),'fact/polarity coefficients',np.round(weights[0],3),np.round(weights[1],3))
np.savez(root/f'{args.output}-probs.npz',train=out[:n],test=out[n:])
test[['id']].assign(label=classes[out[n:].argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/f'{args.output}.csv',index=False)

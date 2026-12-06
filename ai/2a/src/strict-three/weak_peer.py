"""Cross-fit a verifier correction for isolated claims using the existing five encoders."""
import argparse
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

root=Path(__file__).resolve().parent
train,test,sample=[pd.read_csv(root/'data'/f'{part}.csv') for part in ('train','test','sample_submission')]
frame=pd.concat([train,test],ignore_index=True)
labels=np.array(['contradicted','not_stated','supported'])
y=pd.Categorical(train.label,categories=labels).codes
def scores(name):
    with np.load(root/f'{name}-probs.npz') as z:
        return np.vstack((z['train'],z['test']))
parser=argparse.ArgumentParser()
parser.add_argument('--base',default='tta-five-final')
parser.add_argument('--encoders',nargs='+',default=['bert-cf','modern-tta','align','consistent','set'])
parser.add_argument('--output',default='weak-peer')
args=parser.parse_args()
base=scores(args.base)
sim=np.zeros(len(frame))
size=np.zeros(len(frame))
for _,group in frame.groupby('text',sort=False):
    words={i:c.lower().split() for i,c in group.claim.items()}
    for i,left in words.items():
        size[i]=len(words)
        sim[i]=max((SequenceMatcher(None,left,right,autojunk=False).ratio()
                    for j,right in words.items() if j!=i),default=0)
weak=sim<.65
prior=np.log(base.clip(1e-7))
features=[sim[:,None],size[:,None]]
for name in args.encoders:
    logs=np.log(scores(name)[:,[1,2,0]].clip(1e-7))
    features.append(logs-logs.mean(1,keepdims=True))
for name in ['nli.npy','modern-nli.npy']:
    z=np.load(root/name)
    features.append(z.reshape(len(frame),-1))
features=np.column_stack(features)
def predict(fit,held):
    fit=fit[weak[fit]]
    scaler=StandardScaler().fit(features[fit])
    x=np.column_stack((np.ones(len(frame)),scaler.transform(features).clip(-5,5)))
    z=x[fit]
    target=np.eye(3)[y[fit]]
    def loss(flat):
        w=flat.reshape(-1,3)
        logits=prior[fit]+z@w
        obj=(logsumexp(logits,axis=1)-(logits*target).sum(1)).sum()+32*(w*w).sum()
        return obj,(z.T@(softmax(logits,axis=1)-target)+64*w).ravel()
    opt=minimize(loss,np.zeros(3*x.shape[1]),jac=True,method='L-BFGS-B')
    if not opt.success: raise RuntimeError(opt.message)
    rows=held[weak[held]]
    output[rows]=softmax(prior[rows]+x[rows]@opt.x.reshape(-1,3),axis=1)
output=base.copy()
for fit,held in StratifiedGroupKFold(5,shuffle=True,random_state=814).split(train,y,train.text):
    predict(fit,held)
n=len(train)
predict(np.arange(n),np.arange(n,len(frame)))
for mask in (np.ones(n,dtype=bool),weak[:n]):
    print('rows',mask.sum(),'baseline/specialist',
          [round(100*f1_score(y[mask],p[:n][mask].argmax(1),average='macro'),4) for p in (base,output)])
np.savez(root/f'{args.output}-probs.npz',train=output[:n],test=output[n:])
test[['id']].assign(label=labels[output[n:].argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/f'{args.output}.csv',index=False)

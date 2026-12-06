"""Calibrate evidence from an alternative verifier as source length approaches truncation."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('candidate');p.add_argument('alternative');p.add_argument('--output',required=True)
a=p.parse_args()
tr,te,sample=[pd.read_csv(root/'data'/f'{f}.csv') for f in ('train','test','sample_submission')]
frame=pd.concat([tr,te],ignore_index=True)
labels=np.array(['contradicted','not_stated','supported']);y=pd.Categorical(tr.label,categories=labels).codes
def levels(name):
    with np.load(root/f'{name}-probs.npz') as z:
        return np.log(np.vstack([z['train'],z['test']]).clip(1e-8))
origin=levels(a.candidate)
change=levels(a.alternative)-origin
# Length of both inputs matters to a verifier that truncates the shared token budget.
word_count=frame.text.str.split().str.len().to_numpy()+frame.claim.str.split().str.len().to_numpy()
long=np.clip((word_count-80)/105,0,1)
features=np.column_stack([1-long,long])
def scores(ix,weight):
    return origin[ix]+(features[ix]@weight)[:,None]*change[ix]
def calculate(ix):
    def objective(w):
        z=scores(ix,w)
        probs=softmax(z,axis=1)
        probs[np.arange(len(ix)),y[ix]]-=1
        gradient=features[ix].T@np.sum(probs*change[ix],axis=1)/len(ix)
        return (logsumexp(z,axis=1)-z[np.arange(len(ix)),y[ix]]).mean()+.001*(w@w),gradient+.002*w
    opt=minimize(objective,[.15,.3],jac=True,method='L-BFGS-B',bounds=[(0,1)]*2)
    if not opt.success:raise RuntimeError(opt.message)
    return opt.x
held=np.empty((len(tr),3));test=[];test_ix=np.arange(len(tr),len(frame))
for fit,valid in StratifiedGroupKFold(5,shuffle=True,random_state=357).split(tr,y,tr.text):
    w=calculate(fit);held[valid]=softmax(scores(valid,w),axis=1);test.append(softmax(scores(test_ix,w),axis=1));print('short/long',w)
pred=np.mean(test,axis=0)
print('Grouped OOF',100*f1_score(y,held.argmax(1),average='macro'))
np.savez(root/f'{a.output}-probs.npz',train=held,test=pred)
te[['id']].assign(label=labels[pred.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/f'{a.output}.csv',index=False)

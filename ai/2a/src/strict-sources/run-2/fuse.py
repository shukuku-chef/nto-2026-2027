"""Fit a stable global blend on validation posts and retain held predictions for comparisons."""
import argparse
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score

root=Path(__file__).resolve().parent
arg=argparse.ArgumentParser()
arg.add_argument('models',nargs='+',help='Probability file prefixes with alphabetical class order')
arg.add_argument('--output',required=True)
args=arg.parse_args()
tr,te,sample=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test','sample_submission')]
classes=np.array(['contradicted','not_stated','supported'])
y=pd.Categorical(tr.label,categories=classes).codes
probs=[np.load(root/f'{name}-probs.npz') for name in args.models]
train=np.log(np.stack([d['train'] for d in probs]).clip(1e-8))
test=np.log(np.stack([d['test'] for d in probs]).clip(1e-8))
weights=np.asarray([v for v in product(range(6),repeat=len(probs)) if sum(v)==5])/5
candidates=np.einsum('wm,mnc->wnc',weights,train,optimize=True).argmax(2)
held_scores=np.zeros((len(tr),3))
fold_weights=[]
for fit,held in StratifiedGroupKFold(5,shuffle=True,random_state=16).split(tr,y,tr.text):
    scores=[f1_score(y[fit],candidate[fit],average='macro') for candidate in candidates]
    w=weights[np.argmax(scores)]
    held_scores[held]=softmax(np.einsum('m,mnc->nc',w,train[:,held]),axis=1)
    fold_weights.append(w)
w=np.mean(fold_weights,axis=0)
p=softmax(np.einsum('m,mnc->nc',w,test),axis=1)
print('Models',args.models,'fold-averaged weights',w,'grouped OOF',100*f1_score(y,held_scores.argmax(1),average='macro'),flush=True)
np.savez(root/f'{args.output}-probs.npz',train=held_scores,test=p)
te[['id']].assign(label=classes[p.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/f'{args.output}.csv',index=False)

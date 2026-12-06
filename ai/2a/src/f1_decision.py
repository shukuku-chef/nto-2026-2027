"""Cross-fit class offsets for the official macro-F1 decision rule."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('--output',required=True);args=p.parse_args()
tr,te,sample=[pd.read_csv(root/'data'/f'{k}.csv') for k in ('train','test','sample_submission')]
categories=np.array(['contradicted','not_stated','supported'])
y=pd.Categorical(tr.label,categories=categories).codes
z=np.load(root/(args.model+'-probs.npz'))
logp=np.log(z['train'].clip(1e-8));logtest=np.log(z['test'].clip(1e-8))
candidates=[np.zeros(3)]
for a in [-.4,-.2,0,.2,.4]:
    for b in [-.4,-.2,0,.2,.4]:
        v=np.array([a,b,-a-b],dtype=float)
        if np.max(np.abs(v))<=.41 and np.any(v):candidates.append(v)
candidates=np.stack(candidates)
labels=np.stack([(logp+v).argmax(1) for v in candidates])
out=np.zeros_like(logp);biases=[]
for fit,held in StratifiedGroupKFold(5,shuffle=True,random_state=918).split(tr,y,tr.text):
    scores=[f1_score(y[fit],row[fit],average='macro') for row in labels]
    bias=candidates[np.argmax(scores)]
    out[held]=softmax(logp[held]+bias,axis=1);biases.append(bias)
pred=softmax(logtest+np.mean(biases,axis=0),axis=1)
print('macro-F1 decision',100*f1_score(y,out.argmax(1),average='macro'),'bias',np.mean(biases,axis=0))
np.savez(root/(args.output+'-probs.npz'),train=out,test=pred)
te[['id']].assign(label=categories[pred.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/(args.output+'.csv'),index=False)

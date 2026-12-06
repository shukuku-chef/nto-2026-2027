"""Fit grouped linear probes to the hidden representations and their contrast with sibling claims."""
from argparse import ArgumentParser
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifier
from sklearn.preprocessing import normalize,StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from scipy.special import softmax

root=Path(__file__).resolve().parent
p=ArgumentParser();p.add_argument('--baseline',default='compact-modern-dual');p.add_argument('--output',default='dual-states');args=p.parse_args()
tr,te,sample=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test','sample_submission')]
frame=pd.concat([tr,te],ignore_index=True);n=len(tr)
cls=np.array(['contradicted','not_stated','supported']);y=pd.Categorical(tr.label,categories=cls).codes
states=np.load(root/'modern-states.npy',mmap_mode='r');width=states.shape[1]//4
prior=np.load(root/(args.baseline+'-probs.npz'))
base=np.vstack([prior['train'],prior['test']]);near=np.arange(len(frame));similarity=np.zeros(len(frame))
for _,g in frame.groupby('text',sort=False):
    bag={i:s.lower().split() for i,s in g.claim.items()}
    for i in g.index:
        similarity[i],near[i]=max(((SequenceMatcher(None,bag[i],bag[j],autojunk=False).ratio(),j) for j in g.index if j!=i),default=(0,i))
folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=123).split(tr,y,tr.text))
oof=np.zeros((n,4,3));test_folds=np.empty((len(folds),len(te),4,3))
for fold,(fit,held) in enumerate(folds):
    for layer in range(4):
        vec=np.asarray(states[:,layer*width:(layer+1)*width],dtype=np.float32)
        standard=StandardScaler().fit(vec[fit]);x=normalize(standard.transform(vec))
        peer=(x-x[near])*np.maximum(0,(similarity-.4)/.6)[:,None].astype('f')
        design=np.column_stack([x,peer])
        model=RidgeClassifier(alpha=2.5,solver='lsqr',tol=.0005,max_iter=180)
        model.fit(design[fit],y[fit])
        oof[held,layer]=model.decision_function(design[held])
        test_folds[fold,:,layer]=model.decision_function(design[n:])
raw=oof.mean(1);test_raw=test_folds.mean((0,2))
print('hidden-state probe OOF',100*f1_score(y,raw.argmax(1),average='macro'),flush=True)
base_log=np.log(base.clip(1e-7))
out=np.zeros((n,3));weights=[]
for fit,held in folds:
    grid=[0,.25,.5,1.,1.5,2.5,4.]
    w=max(grid,key=lambda w:f1_score(y[fit],(base_log[fit]+w*raw[fit]).argmax(1),average='macro'))
    out[held]=softmax(base_log[held]+w*raw[held],axis=1);weights.append(w)
pred=softmax(base_log[n:]+np.mean(weights)*test_raw,axis=1)
print('state stack',100*f1_score(y,out.argmax(1),average='macro'),'weights',weights,flush=True)
np.savez(root/(args.output+'-probs.npz'),train=out,test=pred)
te[['id']].assign(label=cls[pred.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/(args.output+'.csv'),index=False)

"""Choose separate mixture weights for claims with and without a close textual alternative."""
import argparse
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('base');p.add_argument('other');p.add_argument('--output',required=True)
a=p.parse_args()
tr,te,sample=[pd.read_csv(root/'data'/f'{k}.csv') for k in ('train','test','sample_submission')]
frame=pd.concat([tr,te],ignore_index=True);n=len(tr)
classes=np.array(['contradicted','not_stated','supported']);y=pd.Categorical(tr.label,categories=classes).codes
weak=np.zeros(len(frame),dtype=bool)
for _,group in frame.groupby('text',sort=False):
    ts={i:s.lower().split() for i,s in group.claim.items()}
    for i in ts:
        weak[i]=max((SequenceMatcher(None,ts[i],ts[j],autojunk=False).ratio() for j in ts if j!=i),default=0)<.65
def logits(name):
    with np.load(root/(name+'-probs.npz')) as f:return np.log(np.vstack([f['train'],f['test']]).clip(1e-8))
old,new=logits(a.base),logits(a.other);delta=new-old
grid=[0,.15,.3,.5,.7]
folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=107).split(tr,y,tr.text))
out=np.zeros((n,3));weights=[]
for fit,held in folds:
    selected=[]
    for mask in [weak,~weak]:
        sub=fit[mask[fit]]
        w=max(grid,key=lambda w:f1_score(y[sub],(old[sub]+w*delta[sub]).argmax(1),average='macro'))
        selected.append(w)
    w=np.where(weak[held],*selected)[:,None]
    out[held]=softmax(old[held]+w*delta[held],axis=1);weights.append(selected)
w=np.where(weak[n:],*np.mean(weights,axis=0))[:,None]
test=softmax(old[n:]+w*delta[n:],axis=1)
for label,m in [('all',np.ones(n,bool)),('weak',weak[:n]),('strong',~weak[:n])]:
    print(label,int(m.sum()),'old/new',100*f1_score(y[m],old[:n][m].argmax(1),average='macro'),100*f1_score(y[m],out[m].argmax(1),average='macro'))
print('selected weak/strong',weights)
np.savez(root/(a.output+'-probs.npz'),train=out,test=test)
te[['id']].assign(label=classes[test.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/(a.output+'.csv'),index=False)

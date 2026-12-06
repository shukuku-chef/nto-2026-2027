"""Learn when passage-level or counterfactual NLI probes resolve an uncertain label."""
from pathlib import Path
from argparse import ArgumentParser
from difflib import SequenceMatcher
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

root=Path(__file__).resolve().parent
p=ArgumentParser();p.add_argument('baseline');p.add_argument('--output',default='probe-stack');p.add_argument('--features',default='frozen-probes.npy');p.add_argument('--quantity',action='store_true');p.add_argument('--nested',action='store_true');args=p.parse_args()
tr,te,sample=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test','sample_submission')]
df=pd.concat((tr,te),ignore_index=True);n=len(tr)
classes=np.array(['contradicted','not_stated','supported'])
y=pd.Categorical(tr.label,categories=classes).codes
d=np.load(root/(args.baseline+'-probs.npz'));b=np.vstack([d['train'],d['test']])
raw=np.load(root/args.features)
mask=(raw[:,0]+raw[:,34]>0) if args.quantity else np.ones(len(df),dtype=bool)
nodes=np.column_stack((raw,np.log(b.clip(1e-8))))
x=np.empty((len(df),nodes.shape[1]*3+2))
for _,g in df.groupby('text',sort=False):
    ids=g.index.to_numpy()
    terms={i:c.lower().split() for i,c in g.claim.items()}
    for i in ids:
        neighbors=[(SequenceMatcher(None,terms[i],terms[j],autojunk=False).ratio(),j) for j in ids if i!=j]
        sim,near=max(neighbors,default=(0.,i))
        x[i]=np.r_[nodes[i],nodes[near],nodes[i]-nodes[near],sim,len(ids)]
folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=86).split(tr,y,tr.text))
oof=np.zeros_like(b[:n]);tests=[]
def train_model(fit):
    model=HistGradientBoostingClassifier(max_iter=145,max_leaf_nodes=9,min_samples_leaf=35,l2_regularization=9,random_state=42)
    return model.fit(x[fit],y[fit])
for fit,held in folds:
    model=train_model(fit);oof[held]=model.predict_proba(x[held]);tests.append(model.predict_proba(x[n:]))
oof[~mask[:n]]=b[:n][~mask[:n]]
for pred in tests:pred[~mask[n:]]=b[n:][~mask[n:]]
def mix(a,p,w):return softmax((1-w)*np.log(a.clip(1e-8))+w*np.log(p.clip(1e-8)),axis=1)
out=np.zeros_like(oof);weights=[]
for fit,held in folds:
    calibration=oof[fit]
    if args.nested:
        calibration=np.zeros_like(calibration)
        inner=StratifiedGroupKFold(3,shuffle=True,random_state=236)
        for a,v in inner.split(fit,y[fit],tr.text.iloc[fit]):
            calibration[v]=train_model(fit[a]).predict_proba(x[fit[v]])
        calibration[~mask[fit]]=b[fit][~mask[fit]]
    w=max([0,.2,.4,.6,.8],key=lambda w:f1_score(y[fit],mix(b[fit],calibration,w).argmax(1),average='macro'))
    out[held]=mix(b[held],oof[held],w);weights.append(w)
test=mix(b[n:],np.mean(tests,0),np.mean(weights))
print('probe stack OOF',100*f1_score(y,out.argmax(1),average='macro'),'weights',weights)
np.savez(root/(args.output+'-probs.npz'),train=out,test=test)
te[['id']].assign(label=classes[test.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/(args.output+'.csv'),index=False)

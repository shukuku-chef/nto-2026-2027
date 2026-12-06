"""Distinguish missing evidence first, then learn the direction of a factual disagreement on attested claims."""
from argparse import ArgumentParser
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
root=Path(__file__).resolve().parent
p=ArgumentParser();p.add_argument('baseline');p.add_argument('--encoders',nargs='+',default=['align','bert-cf','set']);p.add_argument('--features',nargs='*',default=['nli.npy']);p.add_argument('--output',default='hierarchical');args=p.parse_args()
tr,te,sample=[pd.read_csv(root/'data'/f'{k}.csv') for k in ('train','test','sample_submission')]
df=pd.concat((tr,te),ignore_index=True);n=len(tr)
classes=np.array(['contradicted','not_stated','supported']);y=pd.Categorical(tr.label,categories=classes).codes
def prob(k):
    z=np.load(root/f'{k}-probs.npz');return np.vstack((z['train'],z['test'])).clip(1e-7,1-1e-7)
def odds(p):return np.log(p.clip(1e-7))-np.log((1-p).clip(1e-7))
def parts(p):
    return np.column_stack([odds(p[:,1]),np.log(p[:,2])-np.log(p[:,0])])
base=prob(args.baseline);prior=parts(base)
stat=np.load(root/'relation-scores.npz');lex=list(np.concatenate([stat['oof'],stat['test']],axis=1))
nodes=np.column_stack([prior,*[parts(prob(k)[:,[1,2,0]]) for k in args.encoders],*[parts(q) for q in lex],*[np.load(root/k) for k in args.features]])
D=nodes.shape[1];features={}
for doc,g in df.groupby('text',sort=False):
    ids=g.index.to_numpy();t={i:c.lower().split() for i,c in g.claim.items()}
    for i in ids:
        sim=sorted(((SequenceMatcher(None,t[i],t[j],autojunk=False).ratio(),j) for j in ids if i!=j),reverse=True)
        feat=[*nodes[i],len(ids),len(t[i]),len(doc)]
        for pos in range(2):
            if pos<len(sim):
                score,j=sim[pos];feat.extend([score,*nodes[j],*(nodes[i]-nodes[j])])
            else:feat.extend([0.]*(1+2*D))
        for cut in [.4,.72]:
            peers=[j for s,j in sim if s>=cut]
            feat.extend([len(peers),*(nodes[peers].mean(0) if peers else np.zeros(D))])
        features[i]=feat
x=np.array([features[i] for i in df.index],dtype='f')
folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=71).split(tr,y,tr.text))
oof=np.zeros((n,2));tests=[]
for fold,(fit,held) in enumerate(folds):
    test_parts=[]
    for k,idx,target in [(0,fit,y==1),(1,fit[y[fit]!=1],y==2)]:
        model=HistGradientBoostingClassifier(max_leaf_nodes=8,max_iter=138,min_samples_leaf=35,l2_regularization=8,random_state=42)
        model.fit(x[idx],target[idx])
        oof[held,k]=odds(model.predict_proba(x[held])[:,1]);test_parts.append(odds(model.predict_proba(x[n:])[:,1]))
    tests.append(np.column_stack(test_parts))
def compose(margins):
    a,b=expit(margins).T
    return np.column_stack([(1-a)*(1-b),a,(1-a)*b])
grid=np.array([(a,b) for a in [0,.25,.5,.75] for b in [0,.25,.5,.75]])
candidates=np.stack([compose(prior[:n]*(1-w)+oof*w).argmax(1) for w in grid])
out=np.zeros_like(base[:n]);chosen=[]
for fit,held in folds:
    w=grid[max(range(len(grid)),key=lambda j:f1_score(y[fit],candidates[j,fit],average='macro'))]
    out[held]=compose(prior[held]*(1-w)+oof[held]*w);chosen.append(w)
w=np.mean(chosen,0);pred=compose(prior[n:]*(1-w)+np.mean(tests,0)*w)
print('hierarchical grouped OOF',100*f1_score(y,out.argmax(1),average='macro'),'neutral/direction strengths',chosen)
np.savez(root/f'{args.output}-probs.npz',train=out,test=pred)
te[['id']].assign(label=classes[pred.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/f'{args.output}.csv',index=False)

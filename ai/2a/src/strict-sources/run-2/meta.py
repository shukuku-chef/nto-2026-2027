"""Fit a cross-validated post-level classifier over out-of-fold model probabilities."""
import argparse
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from scipy.special import softmax
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--encoder',default='bert')
parser.add_argument('--tree',default='bertmix')
parser.add_argument('--frozen',action='store_true')
args=parser.parse_args()
train,test,sample=[pd.read_csv(root/'data'/f'{n}.csv') for n in ('train','test','sample_submission')]
df=pd.concat([train,test],ignore_index=True)
labels=np.array(['contradicted','not_stated','supported'])
y=np.array([list(labels).index(c) for c in train.label])
bert=np.load(root/f'{args.encoder}-probs.npz')
sem=np.concatenate([bert['train'],bert['test']])[:,[1,2,0]]
tree=np.load(root/f'{args.tree}-tree-probs.npz')
tree_probs=np.concatenate([tree['train'],tree['test']])
stats=np.load(root/'relation-scores.npz')
lex,match=np.concatenate([stats['oof'],stats['test']],axis=1)
base=np.column_stack((sem,lex,match,tree_probs))
if args.frozen:
    frozen=np.load(root/'semantic-scores.npz')
    evidence=np.concatenate([frozen['oof'],frozen['test']],axis=1)[1]
    logits=np.load(root/'nli.npy')
    base=np.column_stack((base,evidence,logits))
width=base.shape[1]
features={}
for post,g in df.groupby('text',sort=False):
    indices=g.index.to_numpy()
    u=[s.lower().split() for s in g.claim]
    for k,i in enumerate(indices):
        sims=[]
        for l,j in enumerate(indices):
            if j!=i:sims.append((SequenceMatcher(None,u[k],u[l],autojunk=False).ratio(),j))
        sims.sort(reverse=True)
        row=[*base[i],len(indices),len(u[k])]
        for pos in range(3):
            if pos>=len(sims):
                row.extend([np.nan]*(width+1));continue
            sim,j=sims[pos]
            row.extend([sim,*base[j]])
        for th in [.3,.65]:
            peers=[j for sim,j in sims if sim>=th]
            row.extend(base[peers].mean(0) if peers else np.zeros(width))
        features[i]=row
x=np.array([features[i] for i in range(len(df))])
oof=np.zeros_like(sem[:len(train)]);preds=[]
for tr,va in StratifiedGroupKFold(5,shuffle=True,random_state=42).split(train,y,train.text):
    model=HistGradientBoostingClassifier(max_iter=120,l2_regularization=5,max_leaf_nodes=9,min_samples_leaf=35,random_state=42)
    model.fit(x[tr],y[tr])
    oof[va]=model.predict_proba(x[va])
    preds.append(model.predict_proba(x[len(train):]))
def fusion(p,t,w):
    return softmax(w*np.log(p+1e-10)+(1-w)*np.log(t+1e-10),axis=1)
weights=[0,.25,.5,.75,1.]
scores=[100*f1_score(y,fusion(oof,tree_probs[:len(train)],w).argmax(1),average='macro') for w in weights]
print(dict(zip(weights,scores)))
w=weights[np.argmax(scores)]
p=fusion(np.mean(preds,axis=0),tree_probs[len(train):],w)
out=test[['id']].assign(label=labels[p.argmax(1)]).set_index('id').loc[sample.id].reset_index()
name=args.tree+('-meta-frozen' if args.frozen else '-meta')
out.to_csv(root/f'{name}.csv',index=False)
np.savez(root/f'{name}-probs.npz',train=fusion(oof,tree_probs[:len(train)],w),test=p)

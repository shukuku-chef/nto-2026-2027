from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.special import softmax
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--base',default='bertmix-meta-frozen');args=p.parse_args()
train,test,sample=[pd.read_csv(root/'data'/f'{k}.csv') for k in ('train','test','sample_submission')]
classes=np.array(['contradicted','not_stated','supported']);y=pd.Categorical(train.label,categories=classes).codes
base=np.load(root/f'{args.base}-probs.npz');prob=np.vstack([base['train'],base['test']])
match=np.load(root/'contextual-match.npy');x=np.column_stack([match,np.log(prob.clip(1e-8))])
n=len(train);oof=np.zeros_like(prob[:n]);tt=[]
for fit,held in StratifiedGroupKFold(5,shuffle=True,random_state=21).split(train,y,train.text):
    m=HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=9,min_samples_leaf=30,l2_regularization=7,random_state=42)
    m.fit(x[fit],y[fit]);oof[held]=m.predict_proba(x[held]);tt.append(m.predict_proba(x[n:]))
np.savez(root/'match-probs.npz',train=oof,test=np.mean(tt,0))
print('word-matching grouped F1',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)

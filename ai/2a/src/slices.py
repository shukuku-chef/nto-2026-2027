"""Compare OOF macro-F1 and corrected labels across competition-relevant post slices."""
from argparse import ArgumentParser
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
root=Path(__file__).resolve().parent
p=ArgumentParser();p.add_argument('baseline');p.add_argument('candidate');a=p.parse_args()
tr=pd.read_csv(root/'data/train.csv');y=pd.Categorical(tr.label,categories=['contradicted','not_stated','supported']).codes
old=np.load(root/f'{a.baseline}-probs.npz')['train'].argmax(1);new=np.load(root/f'{a.candidate}-probs.npz')['train'].argmax(1)
similarity=np.zeros(len(y));size=np.zeros(len(y),int)
for _,g in tr.groupby('text',sort=False):
    w={i:c.lower().split() for i,c in g.claim.items()}
    for i in g.index:
        size[i]=len(g)
        similarity[i]=max((SequenceMatcher(None,w[i],w[j],autojunk=False).ratio() for j in g.index if j!=i),default=0)
cut=tr.text.str.len().quantile(.75)
sets={'one claim':size==1,'two claims':size==2,'three or more':size>=3,'similar peer':similarity>=.65,'weak peer':similarity<.65,'long post':tr.text.str.len().to_numpy()>cut,'other post':tr.text.str.len().to_numpy()<=cut,'number in claim':tr.claim.str.contains(r'\d').to_numpy()}
for name,mask in sets.items():
    score=lambda z:float(100*f1_score(y[mask],z[mask],labels=[0,1,2],average='macro'))
    fixed=np.sum(mask&(old!=y)&(new==y));lost=np.sum(mask&(old==y)&(new!=y))
    print(f'{name:16s} n={mask.sum():4d} old={score(old):.3f} new={score(new):.3f} fixed={fixed} lost={lost}')

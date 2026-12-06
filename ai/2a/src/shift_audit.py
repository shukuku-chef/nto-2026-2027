"""Measure whether official train and test differ in observable topic, length or claim structure."""
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import hstack,csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
root=Path(__file__).resolve().parent
records=[]
for split in ('train','test'):
    frame=pd.read_csv(root/'data'/f'{split}.csv')
    for text,g in frame.groupby('text',sort=False):
        claims=g.claim.tolist();parts=[v.split() for v in claims]
        sims=[SequenceMatcher(None,a,b,autojunk=False).ratio() for j,a in enumerate(parts) for b in parts[:j]]
        v=[len(g),len(text),np.mean([len(c) for c in claims]),text.count('⟦'),sum(i.isdigit() for i in text),len(text.splitlines()),max(sims,default=0),np.mean(sims) if sims else 0]
        records.append((split=='test',text+' '+' '.join(claims),v))
y=np.asarray([r[0] for r in records]);raw=np.asarray([r[1] for r in records],dtype=object);tab=np.asarray([r[2] for r in records])
p=np.zeros(len(y))
for fit,held in StratifiedKFold(5,shuffle=True,random_state=42).split(tab,y):
    vec=TfidfVectorizer(analyzer='char',ngram_range=(3,4),min_df=3,max_features=24000,sublinear_tf=True)
    tf=vec.fit_transform(raw[fit]);scaler=StandardScaler();numeric=scaler.fit_transform(np.log1p(tab[fit]))
    x=hstack([tf,csr_matrix(numeric)]);v=hstack([vec.transform(raw[held]),csr_matrix(scaler.transform(np.log1p(tab[held])))])
    model=LogisticRegression(C=.4,max_iter=400,random_state=42).fit(x,y[fit])
    p[held]=model.predict_proba(v)[:,1]
rng=np.random.default_rng(42);scores=[]
for _ in range(600):
    ix=rng.choice(len(y),len(y),replace=True);scores.append(roc_auc_score(y[ix],p[ix]))
print('Held-post split AUC',roc_auc_score(y,p),'95% post bootstrap',np.quantile(scores,[.025,.975]))
print('Post counts',np.bincount(y),'mean claims',tab[~y,0].mean(),tab[y,0].mean())

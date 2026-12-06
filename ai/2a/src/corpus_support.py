"""Test whether support for edited fragments elsewhere in training posts adds to OOF scores."""
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

root = Path(__file__).resolve().parent
train = pd.read_csv(root / 'data/train.csv')
y = pd.Categorical(train.label, categories=sorted(train.label.unique())).codes
with np.load(root / 'compact-run/tta-five-final-probs.npz') as f:
    prior = np.log(f['train'].clip(1e-8)).astype(float)

def tokens(text):
    return [w[:6] for w in re.findall(r'\w+', text.lower().replace('ё','е'))]

def grams(words):
    return {tuple(words[i:i+n]) for n in (1,2,3) for i in range(len(words)-n+1)}

posts = {}
fragments = {}
for post, group in train.groupby('text', sort=False):
    posts[post] = grams(tokens(post))
    claims = {i:tokens(c) for i,c in group.claim.items()}
    for i, words in claims.items():
        others = [v for j,v in claims.items() if i != j]
        peer = max(others, key=lambda v: SequenceMatcher(None, words, v).ratio(), default=[])
        own, other = grams(words), grams(peer)
        fragments[i] = own - other, other - own

def features(indices, counts, training):
    rows = []
    for i in indices:
        source = posts[train.text.iat[i]]
        row = []
        for terms in fragments[i]:
            for n in (1,2,3):
                vals = [counts[t] - int(training and t in source) for t in terms if len(t)==n]
                row.extend([np.mean(np.log1p(vals)) if vals else 0,
                            np.mean(np.array(vals)>0) if vals else 0])
        rows.append(row)
    return np.array(rows)

corrected = prior.copy()
groups = train.text
for fit, held in StratifiedGroupKFold(5,shuffle=True,random_state=817).split(train,y,groups):
    counts = Counter()
    for post in groups.iloc[fit].unique():
        counts.update(posts[post])
    scaler = StandardScaler()
    x = scaler.fit_transform(features(fit,counts,True))
    v = scaler.transform(features(held,counts,False))
    target = np.eye(3)[y[fit]]
    def loss(flat):
        w = flat.reshape(-1,3)
        score = prior[fit] + x @ w
        z = logsumexp(score,axis=1,keepdims=True)
        value = (z.ravel()-(score*target).sum(1)).sum() + 50*(w*w).sum()
        grad = x.T @ (np.exp(score-z)-target) + 100*w
        return value, grad.ravel()
    result = minimize(loss,np.zeros(3*x.shape[1]),jac=True,method='L-BFGS-B')
    if not result.success:
        raise RuntimeError(result.message)
    corrected[held] += v @ result.x.reshape(-1,3)

old, new = prior.argmax(1), corrected.argmax(1)
print('macro-F1', *(100*f1_score(y,p,average='macro') for p in (old,new)))
print('fixed',sum((old!=y)&(new==y)),'lost',sum((old==y)&(new!=y)))

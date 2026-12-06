"""Evaluate evidence from locally expanded acronyms, magnitudes and units."""
from pathlib import Path
import re
from decimal import Decimal
from difflib import SequenceMatcher
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score

root = Path(__file__).resolve().parent
tokens = re.compile(r'[а-яёa-z]+|\d+(?:[.,]\d+)?|[%₽]', re.I)
scales = {'тыс':1000, 'млн':10**6, 'млрд':10**9}
units = {'км':('м',1000),'м':('м',1),'см':('м',.01),'кг':('г',1000),
         'мин':('мин',1),'ч':('мин',60),'руб':('руб',1),'₽':('руб',1),'%':('%',1)}
stems = {'километр':'км','сантиметр':'см','метр':'м','килограмм':'кг',
         'минут':'мин','час':'ч','рубл':'руб','процент':'%','миллиард':'млрд',
         'миллион':'млн','тысяч':'тыс'}
def signature(text):
    ws = tokens.findall(text.replace('ё','е').replace('Ё','Е'))
    numbers, acronyms, phrases = set(), set(), set()
    lower = [w.lower() for w in ws]
    canon = [next((v for k,v in stems.items() if w.startswith(k)), w) for w in lower]
    for i,w in enumerate(ws):
        if w.isalpha() and w.isupper() and 2 <= len(w) <= 7:
            acronyms.add(w.lower())
        if w[0].isdigit():
            value = Decimal(w.replace(',','.'))
            j = i + 1
            if j < len(ws) and canon[j] in scales:
                value *= scales[canon[j]]
                j += 1
            if j < len(ws) and canon[j] in units:
                unit, factor = units[canon[j]]
                numbers.add((unit,value*Decimal(str(factor))))
            else:
                numbers.add(('',value))
        if w.isalpha():
            initials = ''
            for word in lower[i:i+7]:
                if not word.isalpha(): break
                if word in {'в','и','на','по','с','для','о'}: continue
                initials += word[0]
                if len(initials)>=2: phrases.add(initials)
    return numbers, acronyms, phrases

def evidence(q, peer, doc):
    numbers, acronyms, phrases = q
    n, a, p = doc
    changed_n, changed_a = numbers-peer[0], acronyms-peer[1]
    return np.array([len(changed_n & n), len(changed_n - n),
                     len(changed_a & (a|p)), len((phrases-peer[2]) & a),
                     len(numbers & n), len(acronyms & (a|p))],dtype=float).clip(0,3)

train = pd.read_csv(root/'data/train.csv')
labels = pd.Categorical(train.label, categories=['contradicted','not_stated','supported']).codes
x = np.zeros((len(labels),12))
for doc, group in train.groupby('text',sort=False):
    source = signature(doc)
    claims = {i:signature(c) for i,c in group.claim.items()}
    for i,q in claims.items():
        j = max((k for k in claims if k!=i), default=i,
                key=lambda k: SequenceMatcher(None, group.claim[i].lower().split(),group.claim[k].lower().split()).ratio())
        own = evidence(q,claims[j],source)
        x[i] = np.r_[own,own-evidence(claims[j],q,source)]
with np.load(root/'compact-run/tta-five-final-probs.npz') as f:
    prob=f['train'].astype(float)
prior=np.log(prob[:,2].clip(1e-9)/prob[:,0].clip(1e-9))
pred=prob.copy()
for fit, held in StratifiedGroupKFold(5,shuffle=True,random_state=42).split(x,labels,train.text):
    fit=fit[labels[fit]!=1]
    def loss(w):
        z = prior[fit]+x[fit]@w
        y = labels[fit]==2
        return (np.logaddexp(0,z)-z*y).sum()+20*(w@w), x[fit].T@(expit(z)-y)+40*w
    model=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
    assert model.success
    p=expit(prior[held]+x[held]@model.x)
    mass=prob[held,0]+prob[held,2]
    pred[held,0],pred[held,2]=mass*(1-p),mass*p
old,new=prob.argmax(1),pred.argmax(1)
print('OOF', *(100*f1_score(labels,k,average='macro') for k in (old,new)))
print('fixed',sum((old!=labels)&(new==labels)),'lost',sum((old==labels)&(new!=labels)))
groups, posts = pd.factorize(train.text)
def cm(by):
    return np.bincount(groups*9+labels*3+by,minlength=9*len(posts)).reshape(-1,3,3)
def macro(a):
    return np.mean(200*a.diagonal()/(a.sum(0)+a.sum(1)))
a,b = cm(old),cm(new)
rng = np.random.default_rng(42)
deltas = []
for _ in range(2000):
    ix=rng.integers(len(posts),size=len(posts))
    deltas.append(macro(b[ix].sum(0))-macro(a[ix].sum(0)))
print('95% group interval',np.percentile(deltas,[2.5,97.5]))

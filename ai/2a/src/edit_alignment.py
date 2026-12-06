"""Learn source-to-edit lexical associations from supported claims in training posts."""
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

root = Path(__file__).resolve().parent
frame = pd.read_csv(root/'data/train.csv')
y = pd.Categorical(frame.label,categories=['contradicted','not_stated','supported']).codes
with np.load(root/'compact-run/tta-five-final-probs.npz') as data:
    base = data['train'].astype(float)
def tokenize(text):
    return re.findall(r'\d+|[а-яa-z]{2,}',text.lower().replace('ё','е'))
def stem(w):
    return w[:6]
examples = {}
peer = {}
for post,g in frame.groupby('text',sort=False):
    sentences = [tokenize(s) for s in re.split(r'[.!?;\n]+',post) if s.strip()]
    claims = {i:list(map(stem,tokenize(c))) for i,c in g.claim.items()}
    sources = [set(map(stem,s)) for s in sentences] or [set()]
    for i,words in claims.items():
        j = max((k for k in claims if k!=i), default=i,
                key=lambda k: SequenceMatcher(None,words,claims[k],autojunk=False).ratio())
        seq = SequenceMatcher(None,words,claims[j],autojunk=False)
        common, changed = [], []
        for tag,a,b,_,_ in seq.get_opcodes():
            (common if tag=='equal' else changed).extend(words[a:b])
        near = max(sources,key=lambda s: len(s.intersection(common))/np.sqrt(1+len(s)))
        examples[i] = (near, set(changed) if seq.ratio()>.40 else set())
        peer[i] = j

def features(fit,held):
    counts = Counter()
    support = Counter()
    freq = Counter()
    for i in fit:
        if y[i]!=2: continue
        src,tgt=examples[i]
        freq.update(tgt)
        support.update(src)
        counts.update((s,t) for s in src for t in tgt)
    def score(i):
        src,tgt=examples[i]
        associations=[]
        for t in tgt-src:
            # Shrink a word-pair lift towards independence at low support.
            lifts = [np.log1p(counts[s,t]*len(fit)/(3*(support[s]+12)*(freq[t]+6)))
                     for s in src if counts[s,t]]
            associations.append(max(lifts,default=0))
        return np.array([np.mean(associations) if associations else 0,
                         max(associations,default=0)])
    out=[]
    for i in held:
        own,other = score(i),score(peer[i])
        out.append(np.r_[own,own-other])
    return np.asarray(out)
prior = np.log(base[:,2].clip(1e-9)/base[:,0].clip(1e-9))
pred = base.copy()
for fit,held in StratifiedGroupKFold(5,shuffle=True,random_state=744).split(frame,y,frame.text):
    # Even calibration examples must never contribute to their own lexical dictionary.
    x=np.zeros((len(fit),4))
    for a,b in StratifiedGroupKFold(3,shuffle=True,random_state=12).split(fit,y[fit],frame.text.iloc[fit]):
        x[b]=features(fit[a],fit[b])
    use=y[fit]!=1
    x,rows=x[use],fit[use]
    def loss(w):
        z=prior[rows]+x@w
        target=y[rows]==2
        return (np.logaddexp(0,z)-target*z).sum()+8*(w@w),x.T@(expit(z)-target)+16*w
    opt=minimize(loss,np.zeros(4),jac=True,method='L-BFGS-B')
    assert opt.success
    p=expit(prior[held]+features(fit,held)@opt.x)
    mass=base[held,0]+base[held,2]
    pred[held,0],pred[held,2]=mass*(1-p),mass*p
old,new=base.argmax(1),pred.argmax(1)
print('OOF',*(100*f1_score(y,k,average='macro') for k in (old,new)))
print('fixed',sum((old!=y)&(new==y)),'lost',sum((old==y)&(new!=y)))

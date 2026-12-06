"""Recognize paraphrase and corruption patterns in choices using fold-local n-gram evidence."""
import argparse
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from relation import words

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--baseline',default='align-cf')
args = parser.parse_args()
tr,te,sample = [pd.read_csv(root/'data'/f'{name}.csv') for name in ('train','test','sample_submission')]
df = pd.concat((tr,te),ignore_index=True)
classes = np.array(['contradicted','not_stated','supported'])
y = pd.Categorical(tr.label,categories=classes).codes
folds = list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(tr,y,tr.text))
def representation(sentence,marked,other,context,post):
    doc = []
    def emit(name,phrase):
        text = ' '.join(phrase)
        doc.extend(name+'w'+word for word in phrase)
        doc.extend(name+'b'+a+'_'+b for a,b in zip(phrase,phrase[1:]))
        for word in phrase:
            padded = '^'+word+'$'
            doc.extend(name+'g'+padded[i:i+n] for n in (3,4,5) for i in range(len(padded)-n+1))
        doc.extend(name+'p'+text[i:i+5].replace(' ','~') for i in range(len(text)-4) if ' ' in text[i:i+5])
    emit('c',sentence)
    for prefix,terms in [('a',marked),('b',other)]:
        emit(prefix,terms)
        emit(prefix+'u',[w for w in terms if w not in post])
        emit(prefix+'s',[w for w in terms if w in post])
    emit('x',context)
    if marked or other:
        doc.append('edit'+'_'.join(w[:5] for w in marked)+'/'+ '_'.join(w[:5] for w in other))
    return ' '.join(doc)
docs = {}
for post,group in df.groupby('text',sort=False):
    p = set(words(post))
    claims = {i:words(c) for i,c in group.claim.items()}
    for i,a in claims.items():
        b = max((c for j,c in claims.items() if i!=j),key=lambda c:SequenceMatcher(None,a,c,autojunk=False).ratio(),default=[])
        m = SequenceMatcher(None,a,b,autojunk=False)
        own,opposite,context = [],[],[]
        if m.ratio()>.40:
            for op,l,h,k,z in m.get_opcodes():
                if op!='equal':
                    own.extend(a[l:h]);opposite.extend(b[k:z]);context.extend(a[max(0,l-2):min(len(a),h+2)])
        docs[i] = representation(a,own,opposite,context,p)
docs = np.array([docs[i] for i in range(len(df))],dtype=object)
n = len(tr)
oof = np.zeros((n,3));preds = []
for fit,held in folds:
    vec=CountVectorizer(tokenizer=str.split,token_pattern=None,lowercase=False,min_df=2,binary=True,dtype=np.float32)
    x = vec.fit_transform(docs[fit])
    v = vec.transform(docs[np.r_[held,np.arange(n,len(df))]])
    scores = []
    for label in range(3):
        positive = y[fit]==label
        a=np.asarray(x[positive].sum(0)).ravel()+1
        b=np.asarray(x[~positive].sum(0)).ravel()+1
        ratio=np.clip(np.log((a/a.sum())/(b/b.sum())),-4,4)
        weight=.35+np.abs(ratio)
        model=LogisticRegression(C=12,max_iter=500,solver='liblinear',random_state=42)
        model.fit(normalize(x.multiply(weight)),positive)
        scores.append(model.decision_function(normalize(v.multiply(weight))))
    result=softmax(np.stack(scores,axis=1),axis=1)
    oof[held]=result[:len(held)];preds.append(result[len(held):])
p=np.mean(preds,axis=0)
np.savez(root/'edit-language-probs.npz',train=oof,test=p)
base=np.load(root/(args.baseline+'-probs.npz'))
# Tune a small residual contribution on other posts.
logits=np.log(base['train'].clip(1e-8))
boost=np.log(oof.clip(1e-8))
out=np.zeros_like(oof);weights=[]
for fit,held in folds:
    grid=[0,.1,.2,.35,.5,.75]
    strength=max(grid,key=lambda w:f1_score(y[fit],(logits[fit]+w*boost[fit]).argmax(1),average='macro'))
    out[held]=softmax(logits[held]+strength*boost[held],axis=1);weights.append(strength)
test=softmax(np.log(base['test'].clip(1e-8))+np.mean(weights)*np.log(p.clip(1e-8)),axis=1)
name=args.baseline+'-language'
np.savez(root/(name+'-probs.npz'),train=out,test=test)
te[['id']].assign(label=classes[test.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/(name+'.csv'),index=False)
print('Language only',100*f1_score(y,oof.argmax(1),average='macro'),'blend',100*f1_score(y,out.argmax(1),average='macro'),'weights',weights)

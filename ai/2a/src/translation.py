"""Learn paraphrase correspondences from supported training claims and measure changed details."""
import ctypes
from ctypes.util import find_library
from collections import Counter,defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
import math,re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score

root=Path(__file__).resolve().parent
lib=ctypes.CDLL(find_library('stemmer'))
lib.sb_stemmer_new.argtypes=[ctypes.c_char_p,ctypes.c_char_p];lib.sb_stemmer_new.restype=ctypes.c_void_p
lib.sb_stemmer_stem.argtypes=[ctypes.c_void_p,ctypes.c_char_p,ctypes.c_int];lib.sb_stemmer_stem.restype=ctypes.c_char_p
stemmer=lib.sb_stemmer_new(b'russian',b'UTF_8')
numbers={}
for k,g in enumerate(['ноль нуль','один одна одно первого первый','два две двух второй второго','три трех третий третьего','четыре четырех четвертый четвертого','пять пяти пятый пятого','шесть шести шестой шестого','семь семи седьмой седьмого','восемь восьми восьмой восьмого','девять девяти девятый девятого','десять десяти десятый десятого','одиннадцать одиннадцати','двенадцать двенадцати','тринадцать тринадцати','четырнадцать четырнадцати','пятнадцать пятнадцати','шестнадцать','семнадцать','восемнадцать','девятнадцать','двадцать']):
    for w in g.split():numbers[w]=str(k)
@lru_cache(None)
def stem(w):
    if w in numbers:return numbers[w]
    b=w.encode()
    return lib.sb_stemmer_stem(stemmer,b,len(b)).decode() if re.fullmatch(r'[а-я]+',w) else w
def tokens(text):
    return [stem(w) for w in re.findall(r'⟦[^⟧]+⟧|\d+(?:[.,]\d+)?|[а-яa-z]+',text.lower().replace('ё','е'))]
tr,te=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test')]
df=pd.concat([tr,te],ignore_index=True);n=len(tr)
classes=np.array(['contradicted','not_stated','supported']);y=pd.Categorical(tr.label,categories=classes).codes
ptexts={p:tokens(p) for p in df.text.unique()};claims=[tokens(s) for s in df.claim]
rows={}
for post,g in df.groupby('text',sort=False):
    terms=ptexts[post];seen=set(terms)
    for i in g.index:
        a=claims[i];b=max((claims[j] for j in g.index if i!=j),key=lambda j:SequenceMatcher(None,a,j,autojunk=False).ratio(),default=[])
        m=SequenceMatcher(None,a,b,autojunk=False);left=[];right=[];anchor=[]
        for op,l,h,k,v in m.get_opcodes():
            if op!='equal':
                left.extend(a[l:h]);right.extend(b[k:v]);anchor.extend(a[max(0,l-3):l]+a[h:h+3])
        rows[i]=(seen,a,b,left,right,anchor,m.ratio(),terms)
def fit_dict(fit):
    pair=defaultdict(Counter);src=Counter();tgt=Counter()
    for i in fit:
        if y[i]!=2:continue
        words,cl=rows[i][:2];target=set(cl)
        src.update(words);tgt.update(target)
        for v in target:pair[v].update(words)
    lookup={}
    for v,cnt in pair.items():
        scores={}
        for word,m in cnt.items():
            val=(m/max(1,tgt[v]))**.55*(m/max(1,src[word]))**.45*m/(m+2)
            if val>.012:scores[word]=val
        lookup[v]=scores
    return lookup,src
def vector(i,lookup,fr):
    post,a,b,left,right,anchor,ratio,seq=rows[i]
    aw=set(anchor);ctx=set()
    for pos,word in enumerate(seq):
        if word in aw:ctx.update(seq[max(0,pos-6):pos+7])
    def compute(words,target):
        scores=[];exact=[];lex=[];weights=[]
        for word in words:
            if len(word)<2 and not word.isdigit():continue
            matching=lookup.get(word,{})
            sem=max((matching.get(p,0.) for p in target),default=0.)
            sim=max((SequenceMatcher(None,word,p,autojunk=False).ratio() for p in target if word[:2]==p[:2] and len(p)>2),default=0.)
            scores.append(max(sem,int(word in target)));exact.append(int(word in target));lex.append(sim)
            weights.append(min(7.,math.log(1+1900/(1+fr.get(word,0)))))
        if not scores:return np.zeros(10)
        return np.array([len(scores),min(scores),max(scores),np.mean(scores),np.average(scores,weights=weights),
            np.average(exact,weights=weights),sum(exact),np.mean(lex),np.average(lex,weights=weights),min(lex)])
    l=compute(left,post);r=compute(right,post);lc=compute(left,ctx);rc=compute(right,ctx)
    return np.r_[l,r,l-r,lc,rc,lc-rc,compute(a,post),compute(b,post),ratio]
# Independently estimate the dictionary for each held post. Never align a claim with itself during feature construction.
folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=17).split(tr,y,tr.text))
x=np.zeros((len(df),81))
for fit,held in folds:
    lookup,counts=fit_dict(fit)
    x[held]=np.vstack([vector(i,lookup,counts) for i in held])
lookup,counts=fit_dict(np.arange(n))
x[n:]=np.vstack([vector(i,lookup,counts) for i in range(n,len(df))])
np.save(root/'translation-features.npy',x)
base=np.load(root/'bertmix-meta-frozen-probs.npz')
pr=np.concatenate([base['train'],base['test']])
x=np.column_stack([x,np.log(pr.clip(1e-8))])
oof=np.zeros_like(pr[:n]);tests=[]
for fit,held in folds:
    model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=8,min_samples_leaf=40,l2_regularization=8,random_state=42)
    model.fit(x[fit],y[fit]);oof[held]=model.predict_proba(x[held]);tests.append(model.predict_proba(x[n:]))
np.savez(root/'translation-probs.npz',train=oof,test=np.mean(tests,0))
print('Translation OOF',100*f1_score(y,oof.argmax(1),average='macro'))

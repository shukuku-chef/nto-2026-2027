"""Features comparing alternative wording against the same source passage."""
from collections import Counter
from difflib import SequenceMatcher
import math
import re
import numpy as np
from functools import lru_cache

def words(s):
    return re.findall(r'⟦[^⟧]+⟧|\d+(?:[.,]\d+)?|[а-яёa-z]+',s.lower().replace('ё','е'))
@lru_cache(maxsize=100000)
def prefix_similarity(a,b):
    if a.isdecimal() or b.isdecimal():return float(a==b)
    common=0
    for x,y in zip(a,b):
        if x!=y:break
        common+=1
    return common/max(1,min(len(a),len(b)))*(.55+.45*min(len(a),len(b))/max(len(a),len(b),1))
def overlap(seq,post):
    src=set(post)
    left=[w for w in seq if len(w)>2 or w.isdecimal()]
    scores=[max((prefix_similarity(w,v) for v in src if v[0]==w[0]),default=0.) for w in left]
    return [len(left),sum(w in src for w in left),sum(s>=.85 for s in scores),
            sum(s>=.65 for s in scores),min(scores,default=0),np.mean(scores) if scores else 0,
            sum((1-s)*min(10,len(w)) for s,w in zip(scores,left))]
def originals(seq,p):
    pw=set(p)
    vals=[float(w.replace(',','.')) for w in seq if re.fullmatch(r'\d+(?:[.,]\d+)?',w) and len(w)<12]
    pv=[float(w.replace(',','.')) for w in p if re.fullmatch(r'\d+(?:[.,]\d+)?',w) and len(w)<12]
    deltas=[min((abs(v-u) for u in pv),default=9999) for v in vals]
    return [len(vals),sum(v in pv for v in vals),sum(d==1 for d in deltas),min(deltas,default=9999),
            sum(w.startswith('⟦') and w in pw for w in seq),sum(w.startswith('⟦') and w not in pw for w in seq)]
def detail(df):
    out={}
    for t,g in df.groupby('text'):
        p=words(t);c={i:words(val) for i,val in g.claim.items()}
        parts=[words(s) for s in re.split(r'[.!?;\n]',t) if s.strip()] or [p]
        for i,u in c.items():
            sib=max((v for j,v in c.items() if j!=i),key=lambda v:SequenceMatcher(None,u,v,autojunk=False).ratio(),default=[])
            op=SequenceMatcher(None,u,sib,autojunk=False)
            changed=[];other=[];contexts=[];optypes=Counter()
            for name,l,r,k,m in op.get_opcodes():
                if name!='equal':
                    optypes[name]+=1;changed+=u[l:r];other+=sib[k:m];contexts+=u[max(0,l-2):min(len(u),r+2)]
            best=max(parts,key=lambda s:len({x[:5] for x in s}&{x[:5] for x in u}))
            before=np.array(overlap(changed,p));after=np.array(overlap(other,p))
            x=[*before,*after,*(before-after),*originals(changed,p),*originals(other,p),*overlap(u,best),
               *overlap(contexts,best),*overlap(changed,best),*overlap(other,best),
               op.ratio(),len(changed)-len(other),*[optypes[k] for k in ['replace','delete','insert']]]
            out[i]=x
    return np.array([out[i] for i in df.index])

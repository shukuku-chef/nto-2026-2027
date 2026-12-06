import re
from collections import Counter
from difflib import SequenceMatcher
import numpy as np

def sibling_features(df, tokenize):
    out={}
    for post,rows in df.groupby('text'):
        p=tokenize(post)
        ps=set(w[:5] for w in p)
        claims={i:[w[:5] for w in tokenize(c)] for i,c in rows.claim.items()}
        for i,c in claims.items():
            candidates=[]
            for j,b in claims.items():
                if i==j:continue
                a,other=set(c)-set(b),set(b)-set(c)
                matcher=SequenceMatcher(None,c,b,autojunk=False)
                candidates.append([matcher.ratio(),len(set(c)&set(b))/max(1,len(set(c)|set(b))),len(a),len(other),len(a-ps),len(other-ps),len(a&ps),len(other&ps),len(c)-len(b)])
            sib=max(candidates,default=[0]*9)
            detail=[]
            for n in (3,4,5,7):
                cp={w[:n] for w in tokenize(rows.loc[i,'claim']) if len(w)>2}
                pp={w[:n] for w in p}
                miss=cp-pp
                detail += [len(miss),sum(len(w) for w in miss),max(map(len,miss),default=0)]
            sentences=[set(w[:5] for w in tokenize(s)) for s in re.split(r'[.!?\n]',post)]
            best=max(sentences,key=lambda s:len(s.intersection(c)))
            out[i]=sib+detail+[len(best&set(c)),len(set(c)-best),len(candidates)]
    return np.array([out[i] for i in df.index])

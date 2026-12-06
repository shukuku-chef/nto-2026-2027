from difflib import SequenceMatcher
import re
import numpy as np

def edit_documents(df,tokenize):
    docs={}
    for post,g in df.groupby('text'):
        p=tokenize(post)
        pset=set(p)
        stems={w[:4] for w in p}
        claims={i:tokenize(c) for i,c in g.claim.items()}
        for i,c in claims.items():
            sims=[(SequenceMatcher(None,c,b,autojunk=False).ratio(),j) for j,b in claims.items() if j!=i]
            b=claims[max(sims)[1]] if sims else []
            own=[];opp=[];pair=[]
            for typ,l,r,k,m in SequenceMatcher(None,c,b,autojunk=False).get_opcodes():
                if typ=='equal':continue
                own+=c[l:r];opp+=b[k:m]
                pair.append('_'.join(c[l:r])+'__'+'_'.join(b[k:m]))
            docs[i]=' '.join(['C_'+w for w in c]+['U_'+w for w in c if w[:4] not in stems]+['A_'+w for w in own]+['B_'+w for w in opp]+['P_'+w for w in pair]+['M_'+w for w in own if w not in pset]+['H_'+w for w in own if w in pset])
    return [docs[i] for i in df.index]

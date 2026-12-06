"""Change an explicitly stated detail in a training post and reverse the paired labels."""
import re
from difflib import SequenceMatcher
import pandas as pd

def augment(train):
    triples=[]
    for post,group in train.groupby('text',sort=False):
        positives=group[group.label=='supported']
        negatives=group[group.label=='contradicted']
        for i,p in positives.iterrows():
            if negatives.empty:continue
            def tokens(s):
                return re.findall(r'⟦[^⟧]+⟧|[\w]+|[^\w\s]',s.lower())
            a=tokens(p.claim)
            candidates=[]
            for j,n in negatives.iterrows():
                b=tokens(n.claim)
                seq=SequenceMatcher(None,a,b,autojunk=False)
                changes=[(l,r,k,m) for t,l,r,k,m in seq.get_opcodes() if t!='equal']
                if seq.ratio()>=.65 and len(changes)==1:
                    l,r,k,m=changes[0]
                    if 0<r-l<=4 and 0<m-k<=4:
                        candidates.append((seq.ratio(),' '.join(a[l:r]),' '.join(b[k:m]),j))
            if not candidates:continue
            _,old,new,j=max(candidates)
            if old==new or not re.search(r'\w',old):continue
            pattern=r'(?<!\w)'+re.escape(old)+r'(?!\w)'
            if not re.search(pattern,post,re.I) or re.search(r'(?<!\w)'+re.escape(new)+r'(?!\w)',post,re.I):continue
            replacement=re.sub(pattern,lambda _:new,post,flags=re.I)
            triples.extend([(i,replacement,p.claim,'contradicted'),(i,replacement,train.loc[j,'claim'],'supported')])
    return pd.DataFrame(triples,columns=['source','text','claim','label']).drop_duplicates(['text','claim'])

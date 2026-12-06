"""Aggregate mistakes by grammatical edits without printing individual records."""
from difflib import SequenceMatcher
from pathlib import Path
import argparse,re
import numpy as np
import pandas as pd
from transfer_edits import spans

root=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--model',default='bertmix-meta-frozen');args=p.parse_args()
tr=pd.read_csv(root/'data/train.csv')
classes=np.array(['contradicted','not_stated','supported'])
pred=classes[np.load(root/f'{args.model}-probs.npz')['train'].argmax(1)]
rows=[]
for post,g in tr.groupby('text',sort=False):
    chunks={i:spans(c) for i,c in g.claim.items()}
    for i,row in g.iterrows():
        a=[v[0] for v in chunks[i]]
        peers=[(SequenceMatcher(None,a,[v[0] for v in chunks[j]],autojunk=False),j) for j in chunks if j!=i]
        kind='no close peer';present='-'
        if peers:
            m,j=max(peers,key=lambda z:z[0].ratio())
            if m.ratio()>=.55:
                b=[v[0] for v in chunks[j]];ops=[v for v in m.get_opcodes() if v[0]!='equal']
                lhs=[w for _,l,r,_,_ in ops for w in a[l:r]]
                rhs=[w for _,_,_,k,h in ops for w in b[k:h]]
                if any(re.search(r'\d',w) for w in lhs+rhs):kind='numeric/identifier'
                elif len(ops)>1:kind='multiple changes'
                elif not lhs or not rhs:kind='insert/delete'
                elif len(lhs)==len(rhs)==1:kind='one word'
                else:kind='phrase'
                source={w[0][:5] for w in spans(post)}
                left=bool(lhs) and all(w[:5] in source for w in lhs)
                right=bool(rhs) and all(w[:5] in source for w in rhs)
                present=['neither','rhs only','lhs only','both'][2*left+right]
        rows.append([kind,present,pred[i]!=row.label,pred[i]!=row.label and 'not_stated' not in (pred[i],row.label)])
df=pd.DataFrame(rows,columns=['kind','overlap','error','flip'])
print(df.groupby('kind').agg(rows=('error','size'),errors=('error','sum'),supported_contradicted=('flip','sum')).to_string())
print(df.groupby('overlap').agg(rows=('error','size'),errors=('error','sum'),supported_contradicted=('flip','sum')).to_string())

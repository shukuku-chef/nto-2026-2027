"""Rank full posts and matching passages using original and centered E5 vectors."""
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from compare import read,compare
here=Path(__file__).resolve().parent
base=here.parent
data=here/'data'
sys.path.insert(0,str(data))
import score
train,test=[read(data/f'{s}.csv') for s in ('train','test')]
q=pd.concat([train,test])
gold=score.load_gold([str(data/'train.csv')])
cor=pd.read_parquet(data/'corpus.parquet')
day=pd.to_datetime(cor.date).values.astype('datetime64[D]').astype(int)
pid=cor.post_id.to_numpy()
initial=np.load(base/'retrieval-candidates.npz')['idx']
docs=np.load(base/'e5-vectors.npy',mmap_mode='r')[len(q):]
vec=np.load(here/'passage-embeddings.npy',mmap_mode='r')
queries,passages=vec[:len(q)].astype('f'),vec[len(q):].astype('f')
offset=np.load(here/'passage-offsets.npy')
owners=offset[:,0]
first=np.r_[0,np.flatnonzero(np.diff(owners))+1]
parent=owners[first]
mean=docs.mean(0)
def center(x):
    delta=x-mean
    return delta/np.linalg.norm(delta,axis=1,keepdims=True).clip(1e-8)
cdoc=center(docs)
cpiece=center(passages)
cq=center(queries)
def top(x,k):
    k=min(k,len(x))
    j=np.argpartition(-x,k-1)[:k]
    return j[np.argsort(-x[j],kind='stable')]
def terms(s):
    return {w[:5] for w in re.findall(r'\w{3,}',s.lower().replace('ё','е'))}
features,ids,labels=[],[],[]
# A block fits in RAM and avoids reading the whole archive separately for every query.
for start in range(0,len(q),16):
    end=min(start+16,len(q))
    pie=passages@queries[start:end].T
    pc=cpiece@cq[start:end].T
    full=docs@queries[start:end].T
    fc=cdoc@cq[start:end].T
    for k,i in enumerate(range(start,end)):
        r=q.iloc[i]
        age=np.datetime64(r.asked_at,'D').astype(int)-day
        permitted=np.flatnonzero(age>=0)
        if not len(permitted):
            features.append(None); ids.append(np.array([],dtype=int)); labels.append([])
            continue
        sim=full[:,k];cs=fc[:,k]
        passage=sim.copy();passage[parent]=np.maximum(sim[parent],np.maximum.reduceat(pie[:,k],first))
        adjusted=cs.copy();adjusted[parent]=np.maximum(cs[parent],np.maximum.reduceat(pc[:,k],first))
        pool=[initial[i][age[initial[i]]>=0]]
        for window in (permitted,permitted[age[permitted]<=35]):
            if len(window):
                pool.extend(window[top(s[window],48)] for s in (sim,cs,passage,adjusted))
        ix=np.unique(np.concatenate(pool))
        feats=[]
        for s in (sim,cs,passage,adjusted):
            t=s[ix]
            feats.extend([t,t-t.max(),np.argsort(np.argsort(-t,kind='stable'),kind='stable')])
        feats.extend([age[ix],np.log1p(age[ix]),passage[ix]-sim[ix],adjusted[ix]-cs[ix]])
        ranks={j:k for k,j in enumerate(initial[i])}
        qt=terms(r.question)
        named=terms(' '.join(re.findall(r'\b[А-ЯЁ][а-яё]{2,}',r.question)))
        extra=[]
        for j in ix:
            text=cor.text.iat[j] or ''
            t=terms(text)
            idx=np.searchsorted(parent,j)
            if idx<len(parent) and parent[idx]==j:
                a=first[idx]; b=first[idx+1] if idx+1<len(first) else len(offset)
                position=a+int(pc[a:b,k].argmax())
                _,left,right=offset[position]
                snippet=terms(text[left:right])
                location=left/max(len(text),1)
            else: snippet=t;location=0
            extra.append([ranks.get(j,100),len(t&qt),len(named&t),len(terms(text[:150])&qt),len(qt&snippet),
                          len(named&snippet),location,len(text)])
        features.append(np.column_stack([*feats,*np.array(extra).T]).astype('f'))
        ids.append(pid[ix])
        labels.append(np.isin(pid[ix],gold[i]['_G']) if i<len(train) else [])
    if start%192==0: print('queries',end,flush=True)
groups=read(data/'train_groups.csv').loc[train.index,'group']
folds=list(GroupKFold(4).split(train,groups=groups))
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
evidence=['']*len(q)
for fit,held in folds:
    rows=[i for i in fit if features[i] is not None]
    clf=HistGradientBoostingClassifier(max_iter=130,max_leaf_nodes=15,min_samples_leaf=40,
                                        l2_regularization=7,random_state=42)
    clf.fit(np.vstack([features[i] for i in rows]),np.concatenate([labels[i] for i in rows]))
    for i in held:
        if features[i] is None:continue
        probs=clf.predict_proba(features[i])[:,1]
        evidence[i]=' '.join(map(str,ids[i][top(probs,5)]))
for subset,s in [(train,'-oof'),(test,'')]:
    p=read(base/('arithmetic-dense'+s+'.csv')).loc[subset.index]
    p.evidence=evidence[:len(train)] if s else evidence[len(train):]
    p.to_csv(here/('passage'+s+'.csv'))
compare(base/'arithmetic-dense-oof.csv',here/'passage-oof.csv')

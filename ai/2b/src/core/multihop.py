"""Retrieve additional dated evidence from lexical and semantic neighbours of seed posts."""
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
import joblib

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / 'data'))
import score

def words(s):
    return [w[:6] for w in re.findall(r'[а-яёa-z0-9]{2,}',s.lower().replace('ё','е'))]

def top(s,k):
    sel=np.argpartition(s,-k)[-k:]
    return sel[np.argsort(-s[sel],kind='stable')]

def normalize(s):
    return s/max(np.linalg.norm(s),1e-7)

tr,te=[pd.read_csv(root/'data'/f'{p}.csv',dtype=str,keep_default_na=False) for p in ('train','test')]
qs=pd.concat([tr,te],ignore_index=True)
cor=pd.read_parquet(root/'data/corpus.parquet')
docs=cor.text.fillna('').values
ids=cor.post_id.astype(int).to_numpy()
dates=cor.date.to_numpy(dtype='datetime64[D]')
channel=pd.factorize(cor.channel)[0]
kind=pd.get_dummies(cor.channel_type).to_numpy(dtype=np.float32)
vec=TfidfVectorizer(analyzer=words,sublinear_tf=True,min_df=2,dtype=np.float32)
lex=vec.fit_transform(docs).tocsr()
queries=vec.transform(qs.question)
v=np.load(root/'e5-vectors.npy',mmap_mode='r')
qd,dd=v[:len(qs)],v[len(qs):]
initial=np.load(root/'retrieval-candidates.npz')['idx']
rows=[];features=[];labels=[]
for i,r in enumerate(qs.itertuples()):
    allowed=dates<=np.datetime64(r.asked_at)
    seeds=initial[i,:5]
    q=queries[i]
    lexq=(lex@q.T).toarray().ravel()
    dense=dd@qd[i]
    # Frequent terms shared across independent seed posts identify the underlying story.
    weights=np.array([.38,.24,.17,.12,.09],dtype=np.float32)
    expanded=np.asarray(lex[seeds].T@weights).ravel()
    terms=top(expanded,24)
    from scipy.sparse import csr_matrix
    expansion=csr_matrix((expanded[terms],(terms,np.zeros(len(terms),int))),shape=(lex.shape[1],1))
    context=(lex@expansion).toarray().ravel()
    passage=dd@normalize(weights@dd[seeds])
    raw=[lexq,dense,context,passage]
    mixed=[.55*lexq+.45*context,.55*dense+.45*passage]
    for s in raw+mixed:s[~allowed]=-5
    rows_i=np.unique(np.concatenate([initial[i],*[top(s,65) for s in raw[:2]+mixed]]))
    assert allowed[rows_i].all()
    pri={int(doc):k for k,doc in enumerate(initial[i])}
    feats=[s[rows_i] for s in raw+mixed]
    for s in raw+mixed:
        feats.append(s[rows_i]-s[rows_i].max())
        feats.append(np.argsort(np.argsort(-s[rows_i],kind='stable'),kind='stable'))
    age=(np.datetime64(r.asked_at)-dates[rows_i]).astype(float)
    dif=np.abs((dates[rows_i,None]-dates[seeds][None,:]).astype(float))
    dots=dd[rows_i]@dd[seeds].T
    overlap=(lex[rows_i]@lex[seeds].T).toarray()
    self_mask=rows_i[:,None]==seeds[None,:]
    dots[self_mask]=0;overlap[self_mask]=0
    feats.extend([age,np.log1p(age),np.min(dif,axis=1),np.sum(dif<=3,axis=1),
                  np.sum(channel[rows_i,None]==channel[seeds][None,:],axis=1),
                  dots.max(1),dots@weights,overlap.max(1),overlap@weights,
                  [pri.get(j,100) for j in rows_i],np.asarray([len(docs[j]) for j in rows_i])])
    features.append(np.column_stack([*feats,kind[rows_i]]).astype('f'))
    rows.append(rows_i)
    labels.append(np.isin(ids[rows_i],[int(s) for s in str(r.evidence).split() if s.isdigit()]))
    if (i+1)%200==0: print('retrieved',i+1,flush=True)
groups=tr.merge(pd.read_csv(root/'data/train_groups.csv'),on='qid')['group']
orders={}
def fit(train,valid,final=False):
    model=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=12,min_samples_leaf=50,l2_regularization=8,random_state=42)
    model.fit(np.concatenate([features[i] for i in train]),np.concatenate([labels[i] for i in train]))
    if final:joblib.dump(model,root/'multihop-ranker.joblib',compress=3)
    for i in valid:
        s=model.predict_proba(features[i])[:,1]
        orders[i]=ids[rows[i][top(s,5)]]
for a,b in GroupKFold(4).split(tr,groups=groups):fit(a,b)
fit(np.arange(len(tr)),np.arange(len(tr),len(qs)),True)
ret=pd.concat([pd.read_csv(root/f,dtype=str,keep_default_na=False) for f in ['hybrid-oof.csv','hybrid.csv']]).set_index('qid').loc[qs.qid].reset_index()
ret.evidence=[' '.join(map(str,orders[i])) for i in range(len(qs))]
ret.iloc[:len(tr)].to_csv(root/'multihop-oof.csv',index=False)
ret.iloc[len(tr):].to_csv(root/'multihop.csv',index=False)
gold=score.load_gold([str(root/'data/train.csv')])
res=[score.score_item(g,dict(answer=r.answer,evidence=r.evidence.split())) for g,r in zip(gold,ret.itertuples())]
print('weighted AP, overall',np.average([r['e'] for r in res],weights=[r['w'] for r in res]),score.total(res),flush=True)

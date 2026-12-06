"""Estimate which arithmetic operations a question needs from other training stories."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from catboost import CatBoostRanker,Pool
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold

from quantities import candidates,read
from compare import compare

here=Path(__file__).resolve().parent
data=here/'data'
base=here.parent
sys.path.insert(0,str(data))
import score
train,test=[read(data/f'{part}.csv') for part in ('train','test')]
q=pd.concat([train,test])
gold=score.load_gold([str(data/'train.csv')])
groups=read(data/'train_groups.csv').loc[train.index,'group'].values
def load(stem):
    return pd.concat([read(stem.parent/(stem.name+s+'.csv')) for s in ('-oof','')]).loc[q.index]
pred=load(base/'arithmetic-dense')
timeline=load(here/'timeline')
corpus=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
def build(r,ids):
    posts=[(corpus.at[int(j),'text'],pd.Timestamp(corpus.at[int(j),'date']).date()) for j in ids]
    assert all(str(t)<=r.asked_at for _,t in posts)
    return candidates(r,posts,programs=True)
def labels(keys,r):
    target=score.norm(r.answer,r.answer_format)[0]
    return np.array([score.correct(score.norm(a,r.answer_format)[0],target,r.answer_format) for a in keys])
original,augmented={},{}
posterior=np.zeros((len(train),12))
for i,r in enumerate(q.itertuples()):
    if r.answer_format not in ('number','date'):continue
    ix=list(dict.fromkeys((pred.evidence.iat[i]+' '+timeline.evidence.iat[i]).split()))[:8]
    original[i]=build(r,ix)
    if i>=len(train):continue
    refs=[j for j in r.evidence.split() if str(corpus.at[int(j),'date'])<=r.asked_at]
    src=original[i]
    if refs:
        ids=list(dict.fromkeys(refs[:4]+ix))[:8]
        np.random.default_rng(42+i).shuffle(ids)
        augmented[i]=build(r,ids)
        src=augmented[i]
    keys,_,ops=src
    p=ops[labels(keys,r)].sum(0)
    posterior[i]=p/max(p.sum(),1e-8)
lex=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,sublinear_tf=True,dtype=np.float32)
text=q.question+' '+q.unit+' '+q.unit
lex.fit(text.iloc[:len(train)])
z=lex.transform(text)
similarity=.6*(z@z[:len(train)].T).toarray()
v=np.load(base/'e5-vectors.npy',mmap_mode='r')[:len(q)]
similarity+=.4*(v@v[:len(train)].T)
units=q.unit.values
fmt=q.answer_format.values
levels=np.array([{'light':0,'medium':1,'heavy':2}[v] for v in train.level])
numerics=pd.to_numeric(train.answer,errors='coerce').values
folds=list(GroupKFold(4).split(train,groups=groups))
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
def prior(i,fit):
    pool=fit[fmt[fit]==fmt[i]]
    if i<len(train):pool=pool[groups[pool]!=groups[i]]
    sim=similarity[i,pool]+.16*((units[pool]==units[i])&bool(units[i]))
    order=np.argsort(-sim,kind='stable')[:32]
    idx=pool[order]
    w=softmax(11*sim[order])
    p=w@posterior[idx]+.08*posterior[pool].mean(0)+.002
    p/=p.sum()
    diff=w@np.eye(3)[levels[idx]]
    return p,diff,numerics[idx],w
def features(i,src,prior_values):
    keys,x,ops=src
    p,diff,neighbors,w=prior_values
    rows=[]
    for a in keys:
        try:n=float(a)
        except ValueError:n=np.nan
        ok=np.isfinite(neighbors)&np.isfinite(n)
        if ok.any():
            d=abs(np.log1p(abs(n))-np.log1p(abs(neighbors[ok])))
            wn=w[ok]/w[ok].sum()
            num=[wn@np.exp(-d),wn@d,wn@(d<.01),np.min(d),np.log1p(abs(n)),n==int(n),n%10==0]
        else:num=[0,0,0,0,0,0,0]
        rows.append([*p,*diff,*num])
    return np.column_stack([x,np.array(rows),ops,ops*p,np.log(np.maximum(ops@p,1e-15))]).astype('f')
for fold,(fit,held) in enumerate(folds):
    xx,yy,gr,weights=[],[],[],[]
    for i in fit:
        if i not in original:continue
        p=prior(i,fit)
        for k,src in enumerate((original,augmented)):
            if i not in src:continue
            y=labels(src[i][0],q.iloc[i])
            if not y.any() or y.all():continue
            x=features(i,src[i],p)
            xx.append(x);yy.extend(y.astype(int));gr.extend([2*i+k]*len(y))
            weights.extend([(1 if k==0 else .5)*np.sqrt(gold[i]['_w'])]*len(y))
    model=CatBoostRanker(loss_function='PairLogit:max_pairs=150',iterations=330,depth=5,
                         learning_rate=.055,l2_leaf_reg=6,random_seed=42,thread_count=2,
                         verbose=False,allow_writing_files=False)
    model.fit(Pool(np.vstack(xx),label=yy,group_id=gr,group_weight=weights))
    for i in held:
        if i in original:
            keys=original[i][0]
            x=features(i,original[i],prior(i,fit))
            pred.iat[i,pred.columns.get_loc('answer')]=keys[np.argmax(model.predict(x))]
    print('fold',fold,flush=True)
for part,s in [(train,'-oof'),(test,'')]:
    pred.loc[part.index].to_csv(here/('program'+s+'.csv'))
compare(here/'grounded-oof.csv',here/'program-oof.csv')

"""Re-rank the wider retrieval pool against the proposed answer and question."""
from pathlib import Path
import sys
import re
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from evidence_rank import fit_ranker,extra_features
from compare import read

root=Path(__file__).resolve().parent
base=root.parent
data=root/'data'
sys.path.insert(0,str(data))
import score
src=Path(sys.argv[1]).resolve()
name=sys.argv[2]
train,test=[read(data/f'{s}.csv') for s in ('train','test')]
q=pd.concat([train,test])
gold=score.load_gold([str(data/'train.csv')])
def tables(p):
    return pd.concat([read(p.parent/(p.name+end)) for end in ('-oof.csv','.csv')]).loc[q.index]
answers=tables(src)
paths=[src,root/'grounded-support',base/'late',base/'colab/hybrid',base.parent/'cloud-kaggle/2b/cross',base.parent/'cloud-kaggle/2b/dense-tuned',root/'timeline',root/'proof-reader']
retr=[tables(p) for p in paths]
cor=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
ids=cor.index.to_numpy()
index=np.load(base/'retrieval-candidates.npz')
late=np.load(base/'late-features.npy',mmap_mode='r')
emb=np.load(base/'e5-vectors.npy',mmap_mode='r')
assert len(emb)==len(q)+len(cor)
posts=emb[len(q):]
xs=[];ys=[];pools=[];ranks=[]
def words(text):
    return {w[:6] for w in re.findall(r'[а-яa-z0-9]{3,}',text.lower().replace('ё','е'))}
for i,r in enumerate(q.itertuples()):
    lists=[list(map(int,t.evidence.iat[i].split())) for t in retr]
    raw=index['idx'][i]
    hit={ids[j]:k for k,j in enumerate(raw) if j>=0}
    pool=list(dict.fromkeys([p for ls in lists for p in ls]+list(hit)))
    pool=[p for p in pool if str(cor.at[p,'date'])<=r.asked_at]
    pools.append(pool)
    labels=np.isin(pool,gold[i]['_G']) if i<len(train) else []
    ys.append(labels)
    if not pool:xs.append(None);ranks.append([]);continue
    ix=cor.index.get_indexer(pool)
    docs=cor.loc[pool]
    ranks0=np.array([[ls.index(p)+1 if p in ls else 12 for ls in lists] for p in pool])
    ranks.append(ranks0[:,0])
    votes=np.where(ranks0<12,1/(1+ranks0),0)
    sem=posts[ix]
    near=sem@sem.T
    weights=votes.sum(1)
    prior=np.array([[index['ranking'][i,hit[p]],*late[i,hit[p]]] if p in hit else [-2.]+[0.]*late.shape[-1] for p in pool])
    days=(pd.Timestamp(r.asked_at)-pd.to_datetime(docs.date)).dt.days.to_numpy()
    terms=words(r.question);terms_answer=words(answers.answer.iat[i])
    if r.answer_format=='choice' and answers.answer.iat[i] in list('abcd'):
        import json
        opts=json.loads(r.options)
        j=ord(answers.answer.iat[i])-97
        if j<len(opts):terms_answer=words(opts[j])
    lex=[]
    for text in docs.text:
        ss=[words(s) for s in re.split(r'[.!?\n]+',text) if s.strip()] or [set()]
        match=[len(t&terms)/max(1,len(terms)) for t in ss]
        support=[len(t&terms_answer)/max(1,len(terms_answer)) for t in ss]
        lex.append([max(match),max(support),max(a*b for a,b in zip(match,support)),len(ss)])
    top=np.argsort(-weights)[:3]
    x=np.column_stack([ranks0,votes,prior,extra_features(docs,r.question,answers.answer.iat[i],days),lex,days,np.log1p(days),
                       sem@emb[i],near[:,top].mean(1),near[:,0],near@weights/(weights.sum()+1e-6),
                       *(np.full(len(pool),r.answer_format==s) for s in ('number','date','yesno','choice','status'))])
    xs.append(x.astype('float32'))
groups=read(data/'train_groups.csv').loc[train.index,'group'].values
pred=answers[['answer','evidence']].copy()
for fit,held in [*GroupKFold(4).split(train,groups=groups),(np.arange(len(train)),np.arange(len(train),len(q)))]:
    model=fit_ranker(xs,ys,fit,gold)
    for i in held:
        if not pools[i]:continue
        val=model.predict(xs[i])
        order=np.argsort(-val,kind='stable')
        rr=np.empty(len(order));rr[order]=1+np.arange(len(order))
        blend=.62/(1+rr)+.38*np.where(ranks[i]<=5,1/(1+ranks[i]),0)
        chosen=np.argsort(-blend,kind='stable')[:5]
        pred.at[q.index[i],'evidence']=' '.join(str(pools[i][j]) for j in chosen)
for subset,s in ((train,'-oof'),(test,'')):pred.loc[subset.index].to_csv(root/(name+s+'.csv'))

"""Learn article links from co-cited stories and find additional dated evidence."""
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

inp=Path('/kaggle/input')
out=Path('/kaggle/working')
stage=next(inp.rglob('specialists-input.json')).parent/'reference/2b/overnight'
data=next(inp.rglob('qwen-nf4')).parent/'data'
emb=next(inp.rglob('portable-evaluation.json')).parent/'reference/2b/e5-vectors.npy'
split=next(inp.rglob('factorized-input.json')).parent/'kaggle/four-output'
sys.path[:0]=[str(data),str(stage)]
import score,submission
from split_by_ids import reader_folds

def read(p):
    return pd.read_csv(p,dtype=str,keep_default_na=False).set_index('qid')
train,test=[read(data/f'{part}.csv') for part in ('train','test')]
q=pd.concat([train,test])
base=pd.concat([read(next(inp.rglob('merged-evidence'+s+'.csv'))) for s in ('-oof','')]).loc[q.index]
groups=read(data/'train_groups.csv').group.loc[train.index]
gold={g['id']:g for g in score.load_gold([str(data/'train.csv')])}
posts=pd.read_parquet(data/'corpus.parquet',columns=['post_id','date','text']).set_index('post_id')
ids=posts.index.to_numpy()
days=pd.to_datetime(posts.date).to_numpy(dtype='datetime64[D]').astype('int64')
cutoffs=pd.to_datetime(q.asked_at).to_numpy(dtype='datetime64[D]').astype('int64')
v=np.load(emb,mmap_mode='r')
corpus=v[len(q):]
assert len(corpus)==len(posts)
planned,passage=[json.loads((stage/'checks'/f'{s}-search-lists.json').read_text()) for s in ('planned','passage')]
two=json.loads(next(inp.rglob('two-hop-source-lists.json')).read_text())
numbers=json.loads((stage/'checks/numeric-choice-event-candidates.json').read_text())
for c in [planned,passage,two]:assert set(q.index)<=set(c)
prior=[]
anchors=[]
previous=[]
for i,key in enumerate(q.index):
    old=[int(x) for x in base.at[key,'evidence'].split()]
    earlier=[x[key]['rank'] for x in (planned,passage)]
    previous.append(old)
    a=list(dict.fromkeys([*old[:3],*[p for ls in earlier for p in ls[:2]]]))[:3]
    anchors.append(posts.index.get_indexer(a))
    prior.append(set([*old,*(p for ls in earlier for p in ls),*(p for option in numbers.get(key,[]) for p in option['evidence'])]))
    assert all(days[j]<=cutoffs[i] and j>=0 for j in anchors[-1])
noise=re.compile(r'https?://\S+|@[\w_]+|#\w+')
tokens=re.compile(r'[а-яёa-z]{3,}|\d+[.,]?\d*',re.I)
stop=set('что как если это для при был была были уже есть его она они или этой этого тут там всё так все своей своих который которая также года году город города сообщает рассказал этом которые после перед около чтобы из-за будут будет этот эти'.split())
@lru_cache(maxsize=60000)
def fields(i):
    raw=noise.sub(' ',posts.text.iat[i].lower().replace('ё','е'))
    terms=[t if t[0].isdigit() else t[:6] for t in tokens.findall(raw) if t not in stop]
    words=set(terms)
    return words,{t for t in words if t[0].isdigit()},set(zip(terms,terms[1:])),set(terms[:18]),len(terms)
def overlap(x,y):
    n=len(x&y)
    return (n/max(1,len(x|y)),n/max(1,min(len(x),len(y))))
def pair(a,b,similarity):
    x,n,bi,t,l=fields(a);y,m,bj,u,k=fields(b)
    gap=abs(int(days[a])-int(days[b]))
    return [float(similarity),*overlap(x,y),*overlap(bi,bj),*overlap(n,m),*overlap(t,u),
            np.log1p(gap),np.exp(-gap/18),min(l,k)/max(1,l,k)]
def top(scores,shown,k):
    k=min(k,len(shown))
    if not k:return np.array([],dtype=int)
    pool=shown[np.argpartition(-scores[shown],k-1)[:k]]
    return pool[np.argsort(-scores[pool],kind='stable')]
def fit_model(fit):
    stories=defaultdict(set)
    for i in fit:
        key=q.index[i]
        for p in gold[key]['_G']:
            loc=posts.index.get_loc(p)
            assert days[loc]<=cutoffs[i]
            stories[groups.at[key]].add(loc)
    bank=np.array(sorted(set().union(*stories.values())),dtype=int)
    unique={}
    counts=[0,0]
    for i in fit:
        key=q.index[i]; story=groups.at[key]
        for a in posts.index.get_indexer(gold[key]['_G']):
            candidates=[b for b in sorted(stories[story]) if b!=a and days[b]<=cutoffs[i]]
            if not candidates:continue
            sim=corpus[bank]@corpus[a]
            eligible=np.flatnonzero((days[bank]<=cutoffs[i])&np.array([b not in stories[story] for b in bank]))
            close=sim-.025*np.log1p(np.abs(days[bank]-days[a]))
            hard=list(dict.fromkeys([*top(close,eligible,8),*top(sim,eligible,8)]))
            for b,label in [(b,1) for b in candidates]+[(bank[b],0) for b in hard]:
                k=tuple(sorted((int(a),int(b))))
                if k not in unique:
                    unique[k]=(pair(a,b,corpus[a]@corpus[b]),label)
                    counts[label]+=1
                else: assert unique[k][1]==label
    x,y=zip(*unique.values())
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.25,max_iter=500,class_weight='balanced',random_state=42)).fit(x,y)
    return model,counts
def recall_pool(pool,g):
    return [float(bool(pool&g)),float(len(pool&g)>=2),float(g<=pool),len(pool&g)/len(g)]
def run():
    folds=reader_folds(train,groups,split)+[(np.arange(len(train)),np.arange(len(train),len(q)))]
    result=base.copy(); bundles={}; measures={}; counts=[]
    for fit,held in folds:
        model,stats=fit_model(fit)
        counts.append(stats)
        for start in range(0,len(held),12):
            batch=held[start:start+12]
            docs=list(dict.fromkeys(int(a) for i in batch for a in anchors[i]))
            sim=corpus@corpus[docs].T if docs else None
            where={p:j for j,p in enumerate(docs)}
            for i in batch:
                key=q.index[i];old=previous[i]; seen=np.flatnonzero(days<=cutoffs[i])
                potential=set()
                for a in anchors[i]:
                    potential.update(top(sim[:,where[a]],seen,65))
                potential-=set(anchors[i])
                b=np.array(sorted(potential),dtype=int)
                ordered=[]
                if len(b):
                    linked=np.array([model.predict_proba([pair(a,k,sim[k,where[a]]) for k in b])[:,1] for a in anchors[i]])
                    ranked=np.sort(linked,axis=0)
                    query=corpus[b]@v[i]
                    support=ranked[-2] if len(ranked)>1 else np.zeros(len(b))
                    strength=.66*ranked[-1]+.22*support+.12*query
                    order=np.argsort(-strength,kind='stable')
                    ordered=[int(ids[b[j]]) for j in order]
                    for j in order:
                        pid=int(ids[b[j]])
                        if pid in old:continue
                        if base.at[key,'answer'] not in ('no_info','skip') and len(old)>=2 and ranked[-1,j]>=.94 and support[j]>=.70 and query[j]>=.78:
                            pos=min(3,len(old))
                            result.at[key,'evidence']=' '.join(map(str,[*old[:pos],pid,*old[pos:]][:5]))
                        break
                distinct=[p for p in ordered if p not in prior[i]][:24]
                bundles[key]=distinct
                assert all(str(posts.at[p,'date'])<=q.at[key,'asked_at'] for p in distinct)
                if i<len(train):
                    g=set(gold[key]['_G'])
                    if g:
                        oldpool=prior[i]
                        hop=[p for p in two[key]['rank'] if p not in oldpool][:24]
                        measures[key]=(int(len(g)),[recall_pool(pool,g) for pool in (oldpool,oldpool|set(hop),oldpool|set(distinct),oldpool|set(hop)|set(distinct))])
        print('Finished partition',stats,len(held),flush=True)
    by_story=defaultdict(lambda:np.zeros((4,4)))
    denom=defaultdict(float)
    for key,(n,stats) in measures.items():
        w=gold[key]['_w']
        story=groups.at[key]; by_story[story]+=w*np.array(stats);denom[story]+=w
    summaries={}
    for title,keys in [('nonempty',list(measures)),('multi',[k for k in measures if measures[k][0]>=2])]:
        by=defaultdict(lambda:np.zeros((4,4))); weights=defaultdict(float)
        for key in keys:
            g=groups.at[key];w=gold[key]['_w'];by[g]+=w*np.asarray(measures[key][1]);weights[g]+=w
        sorted_g=sorted(by)
        sums=np.array([by[g] for g in sorted_g]);w=np.array([weights[g] for g in sorted_g])
        draws=np.random.default_rng(42).integers(len(w),size=(2000,len(w)))
        change=sums[:,2]-sums[:,1]
        delta=100*change[draws].sum(1)/w[draws].sum(1)[:,None]
        summaries[title]=dict(n=len(keys),stories=len(w),percent=(100*sums.sum(0)/w.sum()).tolist(),interval_link_vs_hop=np.quantile(delta,[.025,.975],axis=0).tolist())
    items=list(gold.values()); data_rows=[]
    for item in items:
        key=item['id'];w=item['_w'];scores=[]
        for frame in (base,result):
            scores.append(score.score_item(item,dict(answer=frame.at[key,'answer'],evidence=frame.at[key,'evidence'].split()))['s'])
        data_rows.append((groups.at[key],w,w*scores[0],w*scores[1]))
    vals=pd.DataFrame(data_rows,columns=['group','weight','old','new']).groupby('group').sum().to_numpy()
    rng=np.random.default_rng(42);boot=vals[rng.integers(len(vals),size=(5000,len(vals)))].sum(1)
    report=dict(counts_negative_positive=counts,coverage_columns=['any','two','all','fraction'],coverage_rows=['prior','prior+existing_twohop24','prior+learned_link24','union'],coverage=summaries,baseline=float(100*vals[:,1].sum()/vals[:,0].sum()),score=float(100*vals[:,2].sum()/vals[:,0].sum()),ci=(100*np.quantile((boot[:,2]-boot[:,1])/boot[:,0],[.025,.975])).tolist())
    for part,subset,s in [('train',train,'-oof'),('test',test,'')]:
        frame=result.loc[subset.index]; path=out/f'event-links{s}.csv';frame.to_csv(path)
        assert not submission.validate_rows(submission.read_csv(path,['qid','answer','evidence'],exact=True),submission.read_csv(data/f'{part}.csv',['qid','answer_format']),set(ids))
        assert all(str(posts.at[int(p),'date'])<=subset.at[k,'asked_at'] for k,row in frame.iterrows() for p in row.evidence.split())
        assert frame.index.equals(subset.index) and (frame.answer==base.loc[subset.index,'answer']).all()
        report[part]={'n':len(frame),'changed':int(frame.ne(base.loc[subset.index]).any(axis=1).sum()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    (out/'event-links-metrics.json').write_text(json.dumps(report,indent=2))
    (out/'event-links-candidates.json').write_text(json.dumps(bundles))
    print(report)
with threadpool_limits(3):
    run()

"""Follow named stories from relevant posts to earlier or later reports on the same event."""
import json
from itertools import combinations
import re
import sys

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold

from interval_pool import root, train, test, questions, posts, by_id, dates, prior, baseline, events, terms, duration
from compare import read, score

groups = read(root/'data/train_groups.csv').loc[train.index,'group']
pools = json.loads((root/'interval-post-pool.json').read_text())
vectors = np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
docs = vectors[len(questions):]
days = dates.astype('int64')
months = pd.to_datetime(posts.date).dt
serial_month = (months.year*12+months.month).to_numpy()
dom = months.day.to_numpy()
pids = posts.post_id.to_numpy()
vectorizer = TfidfVectorizer(analyzer=terms,min_df=2,sublinear_tf=True,dtype=np.float32)
features = vectorizer.fit_transform(posts.text.fillna(''))
readers=[pd.concat([read(root/f'cloud-restricted4{v}{s}.csv') for s in ('-oof','')]) for v in ('','-v1','-v2')]

def top(s, allowed, n):
    if len(allowed)<=n:
        return allowed
    idx=np.argpartition(s[allowed],-n)[-n:]
    return allowed[idx]

def normalized(s):
    return (s-s.mean())/(s.std()+1e-6)

def materials(qid):
    row=questions.loc[qid]
    i=questions.index.get_loc(qid)
    visible=np.flatnonzero(dates<=np.datetime64(row.asked_at))
    anchor=by_id.get_indexer(list(map(int,baseline.at[qid,'evidence'].split()))[:4])
    if not len(anchor):
        anchor=prior[i,:3]
        anchor=anchor[(anchor>=0)&np.isin(anchor,visible)]
    hints=events(row.question)
    lex=(features@vectorizer.transform([*hints,row.question]).T).toarray()
    sem=docs@vectors[i]
    link_lex=(features@features[anchor].T).toarray()
    link_sem=docs@docs[anchor].T
    # Similarity to a post is used to retrieve other posts. Ignore the exact self-match.
    link_lex[anchor,np.arange(len(anchor))]=0
    link_sem[anchor,np.arange(len(anchor))]=0
    link=link_lex.max(1); semantic_link=link_sem.max(1)
    reuse=np.array([normalized(v) for v in [sem,lex[:,2],link,semantic_link]])
    combined=1.1*reuse[0]+.85*reuse[1]+.6*reuse[2]+.65*reuse[3]
    short=list(by_id.get_indexer(pools[qid]['ids']))
    short.extend(top(combined,visible,100))
    for k in range(2):
        short.extend(top(combined+1.6*normalized(lex[:,k]),visible,65))
    for j in range(len(anchor)):
        short.extend(top(.65*normalized(link_lex[:,j])+.65*normalized(link_sem[:,j])+.55*reuse[0]+.3*reuse[1],visible,35))
    ix=np.unique(short)
    assert (dates[ix]<=np.datetime64(row.asked_at)).all()
    prior_ids=[p for p in prior[i] if p>=0]
    ranks={p:r for r,p in enumerate(prior_ids)}
    ax={p:j for j,p in enumerate(anchor)}
    fields=np.column_stack([lex[ix],sem[ix],link[ix],semantic_link[ix],link_lex[ix].mean(1),link_sem[ix].mean(1),
        [ranks.get(p,90) for p in ix],[ax.get(p,6) for p in ix],
        np.log1p(np.datetime64(row.asked_at,'D').astype(int)-days[ix]),combined[ix],lex[ix,0]-lex[ix,1]])
    y=np.zeros((len(ix),2),dtype=bool)
    if qid in train.index:
        g=by_id.get_indexer(list(map(int,row.evidence.split())))
        a=score.norm(row.answer,'number')[0]
        for x,z in combinations(sorted(g,key=lambda p:days[p]),2):
            if days[x]<days[z] and score.correct(float(duration(pd.Timestamp(dates[x]),pd.Timestamp(dates[z]),row.unit)),a,'number'):
                y[:,0]|=ix==x
                y[:,1]|=ix==z
    return ix,fields,y

def proposals_for(qid,models):
    ix,x,_=cache[qid]
    row=questions.loc[qid]
    probs=[np.clip(m.predict_proba(x)[:,1],1e-6,1) for m in models]
    a,b=np.meshgrid(np.argsort(-probs[0])[:30],np.argsort(-probs[1])[:30],indexing='ij')
    a=a.ravel();b=b.ravel()
    mask=days[ix[a]]<days[ix[b]]
    a,b=a[mask],b[mask]
    l,r=ix[a],ix[b]
    m=serial_month[r]-serial_month[l]-(dom[r]<dom[l]).astype(int)
    vals=days[r]-days[l] if row.unit=='дней' else m if 'месяц' in row.unit else m//12
    affinity=np.einsum('ij,ij->i',docs[l],docs[r])
    pair=np.log(probs[0][a])+np.log(probs[1][b])+2*(affinity-.8)
    result={}
    for j in np.argsort(-pair,kind='stable'):
        val=str(vals[j])
        if val not in result:
            result[val]=[float(pair[j]),int(pids[l[j]]),int(pids[r[j]])]
        if len(result)==15:
            break
    mass={}
    if len(pair):
        weights=np.exp(pair-pair.max())
        hist=np.bincount(vals,weights=weights)
        total=np.r_[0,hist.cumsum()]
        possible=np.arange(len(hist))
        lower=np.ceil(possible/1.01-1e-8).astype(int).clip(0,len(hist))
        upper=np.floor(possible/.99+1e-8).astype(int).clip(0,len(hist)-1)
        prob=(total[upper+1]-total[lower])/total[-1]
        for val in np.argsort(-prob,kind='stable'):
            if prob[val]<=0:break
            if any(abs(val-int(old))<=.012*max(val,1) for old in mass):continue
            compatible=np.flatnonzero((lower[val]<=vals)&(vals<=upper[val]))
            if not len(compatible):continue
            j=compatible[pair[compatible].argmax()]
            mass[str(val)]=[float(prob[val]),int(pids[l[j]]),int(pids[r[j]])]
            if len(mass)==15:break
    shortlist=[list(map(int,pids[ix[np.argsort(-prob)[:30]]])) for prob in probs]
    return result,mass,shortlist

cache={q:materials(q) for q in pools}
print('Endpoint recall in the pool:',sum(y[:,0].any() and y[:,1].any() for _,_,y in cache.values()),flush=True)
folds=[*GroupKFold(4).split(train,groups=groups),(np.arange(len(train)),np.arange(len(train),len(questions)))]
candidates={}
posterior={}
endpoints={}
for fit,held in folds:
    models=[]
    for end in (0,1):
        ids=[q for q in train.index[fit] if q in cache and cache[q][2][:,end].any()]
        model=CatBoostClassifier(iterations=200,depth=4,learning_rate=.045,l2_leaf_reg=6,thread_count=2,
             random_seed=42,auto_class_weights='SqrtBalanced',verbose=False,allow_writing_files=False)
        model.fit(np.vstack([cache[q][1] for q in ids]),np.concatenate([cache[q][2][:,end] for q in ids]))
        models.append(model)
    for qid in questions.index[held]:
        if qid in cache:
            candidates[qid],posterior[qid],endpoints[qid]=proposals_for(qid,models)
(root/'linked-intervals.json').write_text(json.dumps(candidates))
(root/'duration-posterior.json').write_text(json.dumps(posterior))
(root/'linked-posts.json').write_text(json.dumps(endpoints))
out=baseline.copy()
for qid,opts in candidates.items():
    if not opts:
        continue
    val=next(iter(opts));_,a,b=opts[val]
    out.at[qid,'answer']=val
    out.at[qid,'evidence']=' '.join(list(dict.fromkeys([str(a),str(b),*out.at[qid,'evidence'].split()]))[:5])
for frame,suffix in [(train,'-oof'),(test,'')]:
    out.loc[frame.index].to_csv(root/f'linked-intervals{suffix}.csv')

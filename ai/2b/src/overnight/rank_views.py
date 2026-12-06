"""Fit answer and evidence models on fixed, label-free archive readings."""
import json
from pathlib import Path
import re
import sys
import numpy as np
from catboost import CatBoostRanker,Pool
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from archive_views import q,cor,passages,data,root,ids,x,offset,words,display
from quantities import candidates
from compare import read
sys.path.insert(0,str(data))
import score,submission

train,test=[read(data/f'{s}.csv') for s in ('train','test')]
groups=read(data/'train_groups.csv').loc[train.index,'group'].values
gold=score.load_gold([str(data/'train.csv')])
views={r['qid']:r for r in map(json.loads,(root/'archive-views.jsonl').read_text().splitlines())}
assert set(views)==set(q.index)
forms=['number','date','yesno','choice','status']
special=['no_info','promised','done','postponed','cancelled','yes','no']
keys,xs,labels=[],[],[]
doc_x,doc_y=[],[]
def same(a,b,fmt):
    return score.correct(score.norm(a,fmt)[0],score.norm(b,fmt)[0],fmt)

for i,r in enumerate(q.itertuples()):
    raw=views[r.Index]
    pids=raw['pids']
    posts=passages(r,pids)
    fmt=r.answer_format
    opts=raw['options']
    logits=np.array(raw['logits'])
    pr=softmax(logits)
    num={}
    if fmt in ('number','date'):
        ka,ma=candidates(r,posts)
        num=dict(zip(ka,ma))
        width=ma.shape[1]
    pool=list(dict.fromkeys([*opts,*num]))
    info=[]
    for a in pool:
        j=opts.index(a) if a in opts else None
        text=display(r,a)
        ts=words(text)
        mh=[len(words(doc)&ts)/max(1,len(ts)) for doc,_ in posts]
        if fmt in ('number','date'):
            match=re.compile(r'(?<!\d)'+re.escape(a)+r'(?!\d)')
            mh=[float(bool(match.search(doc.replace(',','.')))) for doc,_ in posts]
        f=[j is not None,0 if j is None else pr[j],-20 if j is None else logits[j],
           15 if j is None else (logits>logits[j]).sum(),pr.max(),
           same(raw['direct'],a,fmt),len(pool),len(opts),len(r.question),len(raw['sources']),
           mh[0] if mh else 0,max(mh,default=0),sum(mh),sum(h for h,pid in zip(mh,pids) if pid in raw['sources']),
           *(a==s for s in special),*(s==fmt for s in forms),
           *[t in r.question.lower() for t in ('между','во сколько','раньше','позже','план','стал','уже','прош','полных')],
           a in num]
        info.append(f)
    keys.append(pool)
    xs.append((np.asarray(info,dtype='f'),num))
    if i<len(train):labels.append(np.array([same(a,train.answer.iat[i],fmt) for a in pool]))
    sl=slice(offset[i],offset[i+1])
    di=ids[sl]
    ref=raw['sources']
    extra=[[pids.index(j) if j in pids else 12, ref.index(j) if j in ref else 7,
            j in ref, len(ref), pr.max(),*[(fmt==s) for s in forms]] for j in di]
    doc_x.append(np.column_stack([x[sl],extra]) if len(di) else None)
    if i<len(train):doc_y.append(np.isin(di,gold[i]['_G']))
for i,(base,num) in enumerate(xs):
    a=keys[i]
    xs[i]=np.column_stack([base,np.array([num.get(key,np.zeros(width)) for key in a])]).astype('f')
e=np.load(root.parent/'e5-vectors.npy',mmap_mode='r')[:len(q)]
similar=e@e[:len(train)].T
def features(i,fit):
    r=q.iloc[i]
    active=fit[train.answer_format.iloc[fit].values==r.answer_format]
    if i<len(train):active=active[groups[active]!=groups[i]]
    sim=similar[i,active]+.12*((q.unit.iloc[active].values==r.unit)&bool(r.unit))
    nearest=np.argsort(-sim,kind='stable')[:24]
    chosen=active[nearest]
    w=softmax(sim[nearest]*25)
    defaults=train.answer.iloc[chosen]
    extras=[[w@np.array([same(a,b,r.answer_format) for b in defaults])] for a in keys[i]]
    return np.column_stack([xs[i],extras])
folds=list(GroupKFold(4).split(train,groups=groups))
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
answer=['no_info']*len(q)
evidence=['']*len(q)
for k,(fit,held) in enumerate(folds):
    usable=[i for i in fit if labels[i].any() and not labels[i].all()]
    model=CatBoostRanker(loss_function='PairLogit:max_pairs=180',iterations=380,depth=5,
                         learning_rate=.055,l2_leaf_reg=6,random_seed=42,thread_count=2,
                         verbose=False,allow_writing_files=False)
    xx=np.vstack([features(i,fit) for i in usable])
    yy=np.concatenate([labels[i] for i in usable])
    owners=np.concatenate([np.full(len(keys[i]),i) for i in usable])
    weight=np.concatenate([np.full(len(keys[i]),np.sqrt(gold[i]['_w'])) for i in usable])
    model.fit(Pool(xx,label=yy,group_id=owners,group_weight=weight))
    idx=[i for i in fit if doc_x[i] is not None]
    retriever=HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=15,min_samples_leaf=40,
                                             l2_regularization=7,random_state=42)
    retriever.fit(np.vstack([doc_x[i] for i in idx]),np.concatenate([doc_y[i] for i in idx]))
    for i in held:
        a=model.predict(features(i,fit))
        answer[i]=keys[i][a.argmax()]
        if doc_x[i] is not None:
            prob=retriever.predict_proba(doc_x[i])[:,1]
            di=ids[offset[i]:offset[i+1]]
            evidence[i]=' '.join(map(str,di[np.argsort(-prob,kind='stable')[:5]]))
    print('fold',k,flush=True)
import pandas as pd
out=pd.DataFrame({'answer':answer,'evidence':evidence},index=q.index)
for part,s in [(train,'-oof'),(test,'')]:out.loc[part.index].to_csv(root/f'archive-reader{s}.csv')

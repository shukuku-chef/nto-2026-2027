"""Choose evidence lists by the expected first hit and average precision."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from compare import compare, read, score

root = Path(__file__).resolve().parent
data = root/'data'
train,test = [read(data/f'{part}.csv') for part in ('train','test')]
questions = pd.concat([train,test])
groups = read(data/'train_groups.csv').loc[train.index,'group']
gold = {r['id']:r for r in score.load_gold([str(data/'train.csv')])}
posts = pd.read_parquet(data/'corpus.parquet',columns=['date','post_id']).set_index('post_id')
when = pd.to_datetime(posts.date).to_numpy(dtype='datetime64[D]').astype('int64')
vectors = np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
probabilities = json.loads((root/'checks/passage-support-scores.json').read_text())
base = pd.concat([read(root/f'calendar-reader{s}.csv') for s in ('-oof','')])


def build(i,row):
    qid = row.Index
    rank = probabilities.get(qid,{})
    old = base.at[qid,'evidence'].split()
    pool = list(dict.fromkeys([*rank,*old]))
    if not pool:
        return None
    ix = posts.index.get_indexer(list(map(int,pool)))
    assert ix.min() >= 0
    age = np.datetime64(row.asked_at,'D').astype('int64')-when[ix]
    assert age.min() >= 0
    vec = vectors[len(questions)+ix]
    semantic = vec@vectors[i]
    similar = (vec@vec.T).clip(0,1)
    elapsed = np.abs(age[:,None]-age[None,:])
    linked = ((similar-.84)/.15).clip(0,.92)*np.exp(-elapsed/16)
    p = np.array([rank.get(d,.09) for d in pool]).clip(.01,.99)
    joint = linked*np.minimum(p,p[:,None])+(1-linked)*p*p[:,None]
    conditional = 1-linked*.92
    indexes = {doc:j for j,doc in enumerate(pool)}
    before = [indexes[p] for p in old]
    n = len(pool)

    def greedy(alpha):
        chosen = []
        masked = np.zeros(n,dtype=bool)
        for step in range(min(5,n)):
            if chosen:
                ap = (p+joint[:,chosen].sum(1))/(step+1)
                novelty=p*conditional[:,chosen].prod(1)/(step+1)**.35
            else:
                ap=novelty=p
            j=int(np.where(masked,-np.inf,ap+alpha*novelty).argmax())
            chosen.append(j)
            masked[j]=True
        return chosen

    def traits(pick):
        if not pick:
            return np.zeros(13)
        ix = np.array(pick)
        arr = np.ix_(ix,ix)
        pi = p[ix]
        pair = np.tril(joint[arr],k=-1)
        ap = np.sum((pi+pair.sum(1))/np.arange(1,len(ix)+1))
        dependence = np.tril(linked[arr],k=-1)
        extra_p = pi*(1-dependence*.92).prod(1)
        any_hit = 1-np.prod(1-extra_p)
        return np.array([len(ix),pi[0],pi.mean(),pi.min(),ap,any_hit,
                         semantic[ix].mean(),semantic[ix].max(),
                         dependence.sum(),len(set(age[ix])),np.log1p(age[ix].min()),
                         np.log1p(age[ix].max()),len(set(pick)&set(before))])

    rerank=list(np.argsort(-p,kind='stable')[:5])
    candidates=[rerank,greedy(.45),greedy(1.4),greedy(3.0),
                list(dict.fromkeys([*before[:3],*greedy(1.4)]))[:5]]
    orders=list(dict.fromkeys(map(tuple,candidates)))
    original=traits(before)
    answer=base.at[qid,'answer']
    if qid in gold:
        baseline=score.score_item(gold[qid],{'answer':answer,'evidence':old})['s']
    rows,utilities,proofs=[],[],[]
    for selected in orders:
        if list(selected)==before:
            continue
        refs=[pool[j] for j in selected]
        f=traits(selected)
        rows.append([*(row.answer_format==s for s in ('number','date','choice','status','yesno')),
                     row.level=='light',row.level=='heavy',answer in score.SPECIAL,
                     f[0],*original,*f,*list(f-original)])
        proofs.append(' '.join(refs))
        if qid in gold:
            utilities.append(score.score_item(gold[qid],{'answer':answer,'evidence':refs})['s']-baseline)
    return np.array(rows,dtype='float32'),np.array(utilities),proofs


def run():
    cases=[build(i,row) for i,row in enumerate(questions.itertuples())]
    out=base.copy()
    folds=[*GroupKFold(4).split(train,groups=groups),
           (np.arange(len(train)),np.arange(len(train),len(questions)))]
    for fit,held in folds:
        selected=[i for i in fit if cases[i] is not None and len(cases[i][0])]
        x=np.vstack([cases[i][0] for i in selected])
        target=np.concatenate([cases[i][1] for i in selected])
        weight=np.concatenate([np.full(len(cases[i][1]),np.sqrt(gold[questions.index[i]]['_w'])/len(cases[i][1]))
                               for i in selected])
        scaler=StandardScaler().fit(x)
        selector=Ridge(alpha=75).fit(scaler.transform(x),target,sample_weight=weight)
        for i in held:
            if cases[i] is None or not len(cases[i][0]):
                continue
            x,_,proofs=cases[i]
            gain=selector.predict(scaler.transform(x))
            choice=int(gain.argmax())
            if gain[choice]>.035:
                out.at[questions.index[i],'evidence']=proofs[choice]
    for subset,suffix in [(train,'-oof'),(test,'')]:
        r=out.loc[subset.index]
        r.to_csv(root/f'evidence-set-rank{suffix}.csv')
        print(r.evidence.ne(base.loc[subset.index,'evidence']).sum(),'citation changes',suffix or 'test')
    compare(root/'calendar-reader-oof.csv',root/'evidence-set-rank-oof.csv')


if __name__ == '__main__':
    run()

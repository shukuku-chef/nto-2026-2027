"""Estimate which pairs of retrieved posts jointly support a question."""
from functools import lru_cache
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from compare import read, compare

root = Path(__file__).resolve().parent
data = root / 'data'
sys.path.insert(0, str(data))
import score

def load(stem):
    return pd.concat([read(stem.parent / (stem.name + s + '.csv')) for s in ('-oof', '')]).loc[q.index]

train, test = [read(data / (s + '.csv')) for s in ('train', 'test')]
q = pd.concat([train, test])
groups = read(data / 'train_groups.csv').loc[train.index, 'group']
cor = pd.read_parquet(data / 'corpus.parquet').set_index('post_id')
docrow = {j:i for i,j in enumerate(cor.index)}
vectors = np.load(root.parent / 'e5-vectors.npy', mmap_mode='r')
gold = score.load_gold([str(data / 'train.csv')])
cloud = root.parent.parent / 'cloud-kaggle' / '2b'
stems = [cloud/'dense-tuned', cloud/'cross', root.parent/'colab'/'hybrid', root/'matched',
         root/'clauses', root/'passage', root.parent/'late', root.parent/'multihop']
ranks = [load(s).evidence for s in stems]

@lru_cache(maxsize=40000)
def terms(text):
    return {w[:6] for w in re.findall(r'[а-яёa-z0-9]{3,}', text.lower())}

def names(text):
    return {w[:6].lower() for w in re.findall(r'[А-ЯЁ][а-яё]{2,}|[А-ЯЁ]{2,}|\d+[.,]?\d*', text)}

def make(i):
    r = q.iloc[i]
    lists = [list(map(int, col.iat[i].split())) for col in ranks]
    pool = list(dict.fromkeys(j for ls in lists for j in ls))
    n = len(pool)
    if n == 0:
        return [], None, None, None
    d = cor.loc[pool]
    age = (np.datetime64(r.asked_at,'D') - d.date.to_numpy(dtype='datetime64[D]')).astype(int)
    assert age.min() >= 0
    pos = np.array([[ls.index(j)+1 if j in ls else 15 for ls in lists] for j in pool])
    votes = np.where(pos <= 5, 1/(pos+1.), 0).sum(1)
    v = vectors[len(q)+np.array([docrow[j] for j in pool])]
    query = terms(r.question)
    words = [terms(t) for t in d.text]
    title = [terms(t[:140]) for t in d.text]
    ent = [names(t) for t in d.text]
    qent = names(r.question)
    qi = v @ vectors[i]
    node = np.column_stack([votes, qi, age, np.log1p(age), pos, (pos<=5).sum(1),
                            [len(query&t) for t in words], [len(qent&t) for t in ent],
                            [len(query&t) for t in title]])
    left, right = np.triu_indices(n,1)
    cosine = v@v.T
    shared = [words[a]&words[b] for a,b in zip(left,right)]
    pairs = np.column_stack([cosine[left,right], np.abs(age[left]-age[right]),
                             (d.channel.to_numpy()[left]==d.channel.to_numpy()[right]).astype(int),
                             np.minimum(qi[left], qi[right]), np.maximum(qi[left], qi[right]),
                             np.minimum(votes[left], votes[right]), np.maximum(votes[left], votes[right]),
                             [len(t&query) for t in shared],
                             [len(t)/max(1,len(words[a]|words[b])) for t,a,b in zip(shared,left,right)],
                             [len(ent[a]&ent[b]-qent) for a,b in zip(left,right)],
                             [len(title[a]&title[b]) for a,b in zip(left,right)],
                             [len((words[a]|words[b])&query)-max(len(words[a]&query),len(words[b]&query))
                              for a,b in zip(left,right)]])
    truth=np.isin(pool,gold[i]['_G']) if i<len(train) else np.zeros(n,bool)
    return pool,node.astype('f'),pairs.astype('f'),truth

items=[make(i) for i in range(len(q))]
folds=list(GroupKFold(4).split(train,groups=groups))
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
support=['']*len(q)

def model():
    return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=12,min_samples_leaf=40,
                                          l2_regularization=7,random_state=42)

for k,(fit,held) in enumerate(folds):
    train_items=[items[i] for i in fit if len(items[i][0])>1]
    node=model().fit(np.vstack([x for _,x,_,_ in train_items]),np.concatenate([y for _,_,_,y in train_items]))
    pair=model().fit(np.vstack([x for _,_,x,_ in train_items]),
                     np.concatenate([np.logical_and.outer(y,y)[np.triu_indices(len(y),1)] for _,_,_,y in train_items]))
    for i in held:
        pool,x,xy,_=items[i]
        n=len(pool)
        if not n:continue
        point=node.predict_proba(x)[:,1]
        edges=np.zeros((n,n))
        if n>1:
            ij=np.triu_indices(n,1)
            edges[ij]=pair.predict_proba(xy)[:,1]
            edges+=edges.T.copy()
        prior=x[:,0]/max(1,x[:,0].max())
        ranking=.6*point+.15*prior+.25*edges.max(axis=1)
        support[i]=' '.join(str(pool[j]) for j in np.argsort(-ranking,kind='stable')[:5])
    print('fold',k,flush=True)
base=load(root/'few-ground-support')
base['evidence']=support
for part,s in [(train,'-oof'),(test,'')]:
    base.loc[part.index].to_csv(root/f'related{s}.csv')
compare(root/'few-ground-support-oof.csv',root/'related-oof.csv')

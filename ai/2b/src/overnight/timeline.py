"""Find supporting posts across short and long time windows."""
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import GroupKFold

here = Path(__file__).resolve().parent
base = here.parent
data = base / 'data'
sys.path.insert(0, str(data))
import score

def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)

def words(text):
    return [w[:5] for w in re.findall(r'[а-яa-z0-9]+', text.lower().replace('ё', 'е')) if len(w) > 1]

def top(values, count):
    subset = np.argpartition(values, -count)[-count:]
    return subset[np.argsort(-values[subset], kind='stable')]

def rank(values):
    order = np.argsort(-values, kind='stable')
    result = np.empty_like(order)
    result[order] = np.arange(len(order))
    return result

def features():
    corpus = pd.read_parquet(data / 'corpus.parquet')
    dates = pd.to_datetime(corpus.date).values.astype('datetime64[D]').astype(int)
    channels = pd.factorize(corpus.channel)[0]
    types = pd.factorize(corpus.channel_type)[0]
    index = CountVectorizer(analyzer=words, min_df=2, dtype=np.float32)
    docs = index.fit_transform(corpus.text.fillna(''))
    df = docs.getnnz(axis=0)
    idf = np.log1p((len(corpus)-df+.5)/(df+.5))
    lengths = np.asarray(docs.sum(axis=1)).ravel()
    norm = 1.2*(.35+.65*lengths/lengths.mean())
    docs.data = (docs.data*2.2/(docs.data+np.repeat(norm,np.diff(docs.indptr)))*idf[docs.indices]).astype('f')
    docs = docs.tocsc()
    vectors = np.load(base/'e5-vectors.npy', mmap_mode='r')
    passages = vectors[len(questions):]
    assert len(passages) == len(corpus)
    xs, indices = [], []
    for i, row in enumerate(questions.itertuples()):
        age = np.datetime64(row.asked_at,'D').astype(int)-dates
        q = index.transform([row.question])
        lexical = np.asarray(docs[:,q.indices].sum(axis=1)).ravel()
        dense = passages @ vectors[i]
        eligible = np.flatnonzero(age>=0)
        if not len(eligible):
            xs.append(None)
            indices.append(np.array([],dtype=int))
            continue
        pools = []
        windows = [14, 45, 180, 100000]
        for window in windows:
            take = eligible[age[eligible]<=window]
            if len(take):
                for values in (lexical,dense):
                    pools.append(take[top(values[take],min(32,len(take)))])
        candidates = np.unique(np.concatenate(pools))
        lex, sim, days = lexical[candidates], dense[candidates], age[candidates]
        ranks = [rank(v) for v in (lex,sim)]
        fusion = 1/(8+ranks[0])+1/(8+ranks[1])
        temporal = fusion*(.55+.45*np.exp(-days/24))
        anchors = top(temporal,min(8,len(candidates)))
        post_sim = np.asarray(passages[candidates],dtype='f') @ np.asarray(passages[candidates[anchors]],dtype='f').T
        post_sim[np.arange(len(candidates))[:,None]==anchors] = 0
        abs_days = abs(days[:,None]-days[anchors])
        x = [lex,sim,days,np.log1p(days),*ranks,lex/max(lex.max(),1),sim-sim.max(),fusion,temporal,
             lengths[candidates],types[candidates],np.full(len(days),len(q.indices))]
        for window in (7,14,30,90):
            for values in (lex,sim):
                close = days<=window
                r = np.full(len(days),len(days))
                r[close] = rank(values[close])
                x.append(r)
        for limit in (2,4,8):
            similarities = post_sim[:,:limit]
            x.extend([similarities.max(1),similarities.mean(1),
                      (similarities*np.exp(-abs_days[:,:limit]/14)).max(1)])
        tokens = set(words(row.question))
        names = set(words(' '.join(re.findall(r'\b[А-ЯЁ][а-яё]{2,}',row.question))))
        digits = set(re.findall(r'\d+',row.question))
        extra = []
        for j in candidates:
            text = corpus.text.iat[j] or ''
            t = set(words(text))
            overlap = tokens&t
            rare = sum(idf[index.vocabulary_[w]] for w in overlap if w in index.vocabulary_)
            extra.append([len(overlap),rare,len(names&t),len(names-t),
                          len(tokens & set(words(text[:140]))),len(digits & set(re.findall(r'\d+',text))),
                          max((len(tokens&set(words(s))) for s in re.split(r'[.!?\n]',text)),default=0)])
        xs.append(np.column_stack([*x,*np.array(extra).T]).astype('f'))
        indices.append(candidates)
    width = next(x.shape[1] for x in xs if x is not None)
    np.savez_compressed(here/'timeline-features.npz',
                        x=np.vstack([x for x in xs if x is not None]).reshape(-1,width),
                        ids=corpus.post_id.to_numpy()[np.concatenate(indices)],
                        offsets=np.cumsum([0]+[len(a) for a in indices]))

train, test = [read(data/f'{part}.csv') for part in ('train','test')]
questions = pd.concat([train,test],ignore_index=True)
if not (here/'timeline-features.npz').exists():
    features()
if '--features-only' in sys.argv:
    raise SystemExit(0)
cache = np.load(here/'timeline-features.npz')
x, ids, offsets = [cache[k] for k in ('x','ids','offsets')]
owner = np.repeat(np.arange(len(questions)),np.diff(offsets))
gold = score.load_gold([str(data/'train.csv')])
labels = np.zeros(len(x),dtype=bool)
for i,g in enumerate(gold):
    sl = slice(offsets[i],offsets[i+1])
    labels[sl] = np.isin(ids[sl],g['_G'])
groups = read(data/'train_groups.csv').set_index('qid').loc[train.qid,'group']
folds = list(GroupKFold(4).split(train,groups=groups))
folds.append((np.arange(len(train)),np.arange(len(train),len(questions))))
evidence = np.full(len(questions),'',dtype=object)
for fold,(fit,held) in enumerate(folds):
    mask = np.isin(owner,fit)
    clf = HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=15,min_samples_leaf=40,
                                          l2_regularization=8,random_state=42)
    clf.fit(x[mask],labels[mask])
    mask = np.isin(owner,held)
    prob = np.zeros(len(x))
    prob[mask] = clf.predict_proba(x[mask])[:,1]
    for i in held:
        sl = slice(offsets[i],offsets[i+1])
        ix = np.argsort(-prob[sl],kind='stable')[:5]
        evidence[i] = ' '.join(map(str,ids[sl][ix]))
    print('fold',fold,flush=True)
for part, subset in [('train',train),('test',test)]:
    suffix = '-oof.csv' if part=='train' else '.csv'
    pred = read(base/('arithmetic'+suffix)).set_index('qid').loc[subset.qid]
    pred.evidence = evidence[:len(train)] if part=='train' else evidence[len(train):]
    pred.to_csv(here/('timeline'+suffix))
    if part=='train':
        print(score.run(str(here/('timeline'+suffix)),[str(data/'train.csv')])[1],flush=True)

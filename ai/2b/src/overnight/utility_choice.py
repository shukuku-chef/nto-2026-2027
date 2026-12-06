"""Choose between answer and source lists using expected official score gain."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from compare import read, score
from value_features import attributes

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('output')
parser.add_argument('--base',default='event-and-evidence')
parser.add_argument('--extra', nargs='*', default=[])
parser.add_argument('--reader-folds',type=Path)
args = parser.parse_args()
data = root / 'data'
train, test = [read(data / f'{part}.csv') for part in ('train', 'test')]
questions = pd.concat([train, test])
groups = read(data / 'train_groups.csv').loc[train.index, 'group']
gold = score.load_gold([str(data / 'train.csv')])
posts = pd.read_parquet(data / 'corpus.parquet').set_index('post_id')
vectors = np.load(root.parent / 'e5-vectors.npy', mmap_mode='r')
sources = [args.base, 'three-source-metric', 'complete-answer-evidence',
           'cloud-restricted4', 'cloud-restricted4-v1', 'cloud-restricted4-v2', *args.extra]
tables = [pd.concat([read(root / f'{name}{suffix}.csv') for suffix in ('-oof','')]).loc[questions.index]
          for name in sources]
conf = [json.loads((root / f'{name}-confidence.json').read_text()) for name in sources[3:6]]
likelihood = json.loads((root / 'complete-answer-scores.json').read_text())
families = ('number', 'date', 'choice', 'yesno', 'status')

def agrees(a, b, fmt):
    return score.correct(score.norm(a,fmt)[0],score.norm(b,fmt)[0],fmt)

def tokens(text):
    return set(re.findall(r'[а-яa-z0-9]{3,}', text.lower().replace('ё','е')))

def make(i, question):
    fmt = question.answer_format
    current = [tuple(t.iloc[i]) for t in tables]
    base = current[0]
    options = list(dict.fromkeys(current))
    if len(options) == 1:
        return np.empty((0,0)),np.empty(0),[]
    qid=question.Index
    labels=likelihood[qid]
    values=dict(zip(labels['options'],labels['logits']))
    docids=list(dict.fromkeys(int(n) for a,es in current for n in es.split()))
    docs=posts.loc[docids]
    positions=posts.index.get_indexer(docids)
    similarities=vectors[len(questions)+positions]@vectors[i]
    query=tokens(question.question)
    wq={s[:5] for s in query}
    dates=pd.to_datetime(docs.date)
    ages=(pd.Timestamp(question.asked_at)-dates).dt.days.to_numpy()
    assert ages.min(initial=0)>=0
    lexical=[len(wq&{s[:5] for s in tokens(s)})/max(1,len(wq)) for s in docs.text]
    doc={str(p):(sim,lex,age) for p,sim,lex,age in zip(docids,similarities,lexical,ages)}
    cite_votes={str(p):sum(1/(1+j) for _,es in current for j,n in enumerate(es.split()) if int(n)==p)
                for p in docids}
    guesses=[v for v,_ in current]
    feature_extractor=attributes(question,list(docs.itertuples()),guesses)
    def traits(option):
        a,evidence=option
        ids=evidence.split()
        sem,lex,age=map(np.array,zip(*(doc[p] for p in ids))) if ids else (np.array([]),)*3
        votes=[agrees(a,b,fmt) for b in guesses]
        raw=max((lp for b,lp in values.items() if agrees(a,b,fmt)),default=-23)
        distinct=[n for n,_ in current if agrees(a,n,fmt)]
        first=ids[0] if ids else ''
        citations=[cite_votes[p] for p in ids]
        ev_match=[len(set(ids[:3])&set(es.split()[:3])) for _,es in current]
        agreement=[f[qid]['confidence']*v for f,v in zip(conf,votes[3:6])]
        match_answer=feature_extractor(a)[:17]
        return np.array([len(ids), np.max(sem,initial=0), sem[0] if len(sem) else 0,
            np.max(lex,initial=0), lex[0] if len(lex) else 0,
            np.log1p(np.min(age,initial=900)),np.log1p(np.max(age,initial=0)),
            cite_votes.get(first,0),sum(citations),*ev_match,
            *votes,sum(votes),len(distinct),raw,*agreement,a in score.SPECIAL,*match_answer],dtype='float32')

    baseline = traits(base)
    before = score.score_item(gold[i],{'answer':base[0],'evidence':base[1].split()})['s'] if i<len(train) else 0.
    X,y=[],[]
    for option in options[1:]:
        current_features=traits(option)
        X.append([*(fmt==v for v in families),len(query),len(set(guesses)),question.unit in ('дней','месяцев','полных месяцев'),
                  agrees(option[0],base[0],fmt),*baseline,*current_features,*list(current_features-baseline)])
        if i<len(train):
            result={'answer':option[0],'evidence':option[1].split()}
            y.append(score.score_item(gold[i],result)['s']-before)
    return np.array(X,dtype='float32'),np.array(y),options[1:]

cache=[make(i,q) for i,q in enumerate(questions.itertuples())]
result=tables[0].copy()
if args.reader_folds:
    from split_by_ids import reader_folds
    splits=reader_folds(train,groups,args.reader_folds)
else:
    splits=list(GroupKFold(4).split(train,groups=groups))
splits.append((np.arange(len(train)),np.arange(len(train),len(questions))))
for fit, held in splits:
    eligible=[i for i in fit if len(cache[i][0])]
    X=np.vstack([cache[i][0] for i in eligible])
    y=np.concatenate([cache[i][1] for i in eligible])
    weights=np.concatenate([np.full(len(cache[i][1]), np.sqrt(gold[i]['_w'])/len(cache[i][1])) for i in eligible])
    weights/=weights.mean()
    scale=StandardScaler().fit(X)
    simple=Ridge(alpha=150).fit(scale.transform(X),y,sample_weight=weights)
    nonlinear=HistGradientBoostingRegressor(max_iter=130, max_leaf_nodes=9, min_samples_leaf=65,
                                           l2_regularization=7,random_state=42).fit(X,y,sample_weight=weights)
    for i in held:
        x,_,options=cache[i]
        if not len(x):
            continue
        gain=.45*simple.predict(scale.transform(x))+.55*nonlinear.predict(x)
        pick=int(gain.argmax())
        if gain[pick]>.06:
            result.iloc[i]=options[pick]
for table,suffix in [(train,'-oof'),(test,'')]:
    result.loc[table.index].to_csv(root/f'{args.output}{suffix}.csv')

"""Learn relative ranks of dates and quantities from retrieved and annotated passages."""
from datetime import date
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from catboost import CatBoostRanker,Pool
from sklearn.model_selection import GroupKFold

from quantities import candidates,read
from compare import compare

parser=argparse.ArgumentParser()
parser.add_argument('--rich',action='store_true')
parser.add_argument('--base-stem',type=Path)
parser.add_argument('--append-retrieval',type=Path)
parser.add_argument('--output')
args=parser.parse_args()
stem=args.output or ('witness' if args.rich else 'grounded')
here=Path(__file__).resolve().parent
data=here/'data'
sys.path.insert(0,str(data))
import score

def extra_features(r,keys):
    asked=date.fromisoformat(r.asked_at)
    feats=[]
    for a in keys:
        try:
            numeric=float(a)
        except ValueError:
            numeric=0
        try:
            lag=(asked-date.fromisoformat(a)).days
        except ValueError:
            lag=0
        feats.append([numeric==int(numeric),numeric<0,1<=numeric<=31,
                      numeric>1000,1900<=numeric<=2050,numeric%10==0,
                      np.sign(lag)*np.log1p(abs(lag)),abs(lag)<=30,abs(lag)<=7,
                      lag<0,r.unit in ('человек','зрителей','мест'),r.unit in ('руб','млн руб','тыс. руб'),
                      'полных' in r.unit,len(r.question)])
    return np.array(feats,dtype='f')

train,test=[read(data/f'{part}.csv') for part in ('train','test')]
q=pd.concat([train,test])
base=here.parent
def load(stem):
    return pd.concat([read(stem.parent/(stem.name+s+'.csv')) for s in ('-oof','')]).loc[q.index]
pred=load(args.base_stem or base/'arithmetic-dense')
extra=load(args.append_retrieval) if args.append_retrieval else None
timeline=load(here/'timeline')
corpus=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
gold=score.load_gold([str(data/'train.csv')])
groups=read(data/'train_groups.csv').loc[train.index,'group']
def pool(i,r,ids):
    posts=[(corpus.at[int(j),'text'],pd.Timestamp(corpus.at[int(j),'date']).date()) for j in ids]
    assert all(str(d)<=r.asked_at for _,d in posts)
    keys,x=candidates(r,posts,rich=args.rich)
    return keys,np.column_stack([x,extra_features(r,keys)])
original,augmented={},{}
rng=np.random.default_rng(42)
for i,r in enumerate(q.itertuples()):
    if r.answer_format not in ('number','date'):continue
    ix=list(dict.fromkeys((pred.evidence.iat[i]+' '+timeline.evidence.iat[i]).split()))[:8]
    if extra is not None:
        current=pred.evidence.iat[i].split()
        planned=extra.evidence.iat[i].split()
        other=timeline.evidence.iat[i].split()
        ix=list(dict.fromkeys([*current[:3],*planned[:3],*other[:2],*current[3:],*planned[3:],*other[2:]]))[:8]

    original[i]=pool(i,r,ix)
    if extra is not None:
        pred.iat[i,pred.columns.get_loc('evidence')]=' '.join(ix[:5])
    if i>=len(train):continue
    # Gold evidence enriches fitting only. It never appears in a held-out feature matrix.
    positive=[str(j) for j in gold[i]['_G'] if str(corpus.at[j,'date'])<=r.asked_at]
    if positive:
        examples=list(dict.fromkeys(positive[:4]+ix))[:8]
        rng.shuffle(examples)
        augmented[i]=pool(i,r,examples)
folds=list(GroupKFold(4).split(train,groups=groups))
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
ranked={}
for k,(fit,held) in enumerate(folds):
    xx,yy,gr,weights=[],[],[],[]
    for i in fit:
        if i not in original:continue
        fmt=train.answer_format.iat[i]
        target=score.norm(train.answer.iat[i],fmt)[0]
        for j,source in enumerate((original,augmented)):
            if i not in source:continue
            keys,x=source[i]
            y=[int(score.correct(score.norm(a,fmt)[0],target,fmt)) for a in keys]
            if not any(y) or all(y):continue
            xx.append(x)
            yy.extend(y)
            gr.extend([2*i+j]*len(y))
            weights.extend([(1 if j==0 else .5)*np.sqrt(gold[i]['_w'])]*len(y))
    model=CatBoostRanker(loss_function='PairLogit:max_pairs=150',iterations=330,depth=5,
                         learning_rate=.055,l2_leaf_reg=6,random_seed=42,thread_count=2,
                         verbose=False,allow_writing_files=False)
    model.fit(Pool(np.vstack(xx),label=yy,group_id=gr,group_weight=weights))
    for i in held:
        if i not in original:continue
        keys,x=original[i]
        logits=model.predict(x)
        top=np.argsort(-logits,kind='stable')[:12]
        ranked[q.index[i]]=[(keys[j],float(logits[j])) for j in top]
        pred.iat[i,pred.columns.get_loc('answer')]=keys[top[0]]
    print('fold',k,flush=True)
(here/(stem+'-ranks.json')).write_text(json.dumps(ranked))
for subset,s in [(train,'-oof'),(test,'')]:
    pred.loc[subset.index].to_csv(here/(stem+s+'.csv'))
compare(here/'quantities-oof.csv',here/(stem+'-oof.csv'))

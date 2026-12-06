"""Use span probabilities to rank single facts and pairs of operands."""
from pathlib import Path
import argparse
import json
import sys
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRanker,Pool
from sklearn.model_selection import GroupKFold
from quantities import candidates,read
from compare import compare

here=Path(__file__).resolve().parent
data=here/'data'
base=here.parent
sys.path.insert(0,str(data))
import score
parser=argparse.ArgumentParser()
parser.add_argument('model',choices=['tiny','base'])
args=parser.parse_args()
cache=joblib.load(here/('qa-'+args.model+'-spans.joblib'))
train,test=[read(data/f'{s}.csv') for s in ('train','test')]
q=pd.concat([train,test])
def get(stem):
    return pd.concat([read(stem.parent/(stem.name+s+'.csv')) for s in ('-oof','')]).loc[q.index]
pred=get(base/'arithmetic-dense')
extra=get(here/'timeline').evidence
corpus=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
gold=score.load_gold([str(data/'train.csv')])
groups=read(data/'train_groups.csv').loc[train.index,'group']

def make(i,r,ids):
    posts=[(corpus.at[int(j),'text'],pd.Timestamp(corpus.at[int(j),'date']).date()) for j in ids]
    assert all(str(t)<=r.asked_at for _,t in posts)
    keys,x=candidates(r,posts)
    trace=candidates(r,posts,set(keys))
    lookup={}
    missing=np.array([-28,-22,-12,-12],dtype='f')
    def emphasis(doc,pos,val):
        key=(doc,pos,val)
        if key in lookup:return lookup[key]
        available=[]
        if doc<len(ids):
            for part in range(3):
                item=cache.get((i,ids[doc],part))
                if item is None:continue
                points,values=item
                if not len(points):continue
                if pos==0 and str(posts[doc][1])==val:
                    rows=values[points<0]
                else:
                    n=np.searchsorted(points,pos,side='right')-1
                    rows=values[max(0,n):n+2] if n>=0 and abs(points[n]-pos)<16 else []
                if len(rows):available.append(np.max(rows,axis=0))
        v=np.vstack(available) if available else np.array([missing])
        result=np.r_[v[0],v.max(0),v[-1]]
        lookup[key]=result
        return result
    features=[]
    for a in keys:
        pairs=[]
        for op,j,p,v1,k,t,v2 in trace.get(a,[]):
            left=emphasis(j,p,v1);right=emphasis(k,t,v2)
            pairs.append(np.r_[np.minimum(left,right),np.maximum(left,right),left+right,
                               max(left[0]+right[-4],right[0]+left[-4]),op])
        if not pairs:pairs=[np.r_[np.tile(missing,9),-56,-1]]
        values=np.array(pairs)
        features.append(np.r_[values[0],values.max(0),values.mean(0)])
    return keys,np.column_stack([x,np.array(features)]).astype('f')

normal,augmented={},{}
for i,r in enumerate(q.itertuples()):
    if r.answer_format not in ('number','date'):continue
    ix=list(dict.fromkeys((pred.evidence.iat[i]+' '+extra.iat[i]).split()))[:8]
    normal[i]=make(i,r,ix)
    if i<len(train):
        positives=[j for j in r.evidence.split() if str(corpus.at[int(j),'date'])<=r.asked_at]
        if positives:
            ids=list(dict.fromkeys(positives[:4]+ix))[:8]
            np.random.default_rng(42+i).shuffle(ids)
            augmented[i]=make(i,r,ids)
folds=list(GroupKFold(4).split(train,groups=groups))
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
scored={}
for k,(fit,held) in enumerate(folds):
    xx,yy,gr,weights=[],[],[],[]
    for i in fit:
        if i not in normal:continue
        r=q.iloc[i]
        target=score.norm(r.answer,r.answer_format)[0]
        for v,src in enumerate((normal,augmented)):
            if i not in src:continue
            keys,x=src[i]
            y=[int(score.correct(score.norm(a,r.answer_format)[0],target,r.answer_format)) for a in keys]
            if not any(y) or all(y):continue
            xx.append(x);yy.extend(y);gr.extend([2*i+v]*len(y))
            weights.extend([(1 if v==0 else .5)*np.sqrt(gold[i]['_w'])]*len(y))
    model=CatBoostRanker(loss_function='PairLogit:max_pairs=150',iterations=330,depth=5,
                         learning_rate=.055,l2_leaf_reg=6,random_seed=42,thread_count=2,
                         verbose=False,allow_writing_files=False)
    model.fit(Pool(np.vstack(xx),label=yy,group_id=gr,group_weight=weights))
    for i in held:
        if i in normal:
            keys,x=normal[i]
            z=model.predict(x)
            order=np.argsort(-z,kind='stable')[:12]
            scored[q.index[i]]=[(keys[j],float(z[j])) for j in order]
            pred.iat[i,pred.columns.get_loc('answer')]=keys[order[0]]
    print('fold',k,flush=True)
stem='qa-'+args.model
(here/(stem+'-ranks.json')).write_text(json.dumps(scored))
for subset,s in [(train,'-oof'),(test,'')]:
    pred.loc[subset.index].to_csv(here/(stem+s+'.csv'))
compare(here/'grounded-oof.csv',here/(stem+'-oof.csv'))

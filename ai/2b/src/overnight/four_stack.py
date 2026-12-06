"""Combine independent readings from the same compressed model."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from compare import read,compare

here=Path(__file__).resolve().parent
data=here/'data'
base=here.parent
sys.path.insert(0,str(data))
import score,submission
parser=argparse.ArgumentParser()
parser.add_argument('stage')
parser.add_argument('readers',nargs='+')
parser.add_argument('--pairwise',action='store_true')
parser.add_argument('--judge-scores',action='store_true')
parser.add_argument('--score-file',type=Path,help='Alternative likelihoods for the proposed answers.')
parser.add_argument('--confidence',action='store_true')
parser.add_argument('--citation-votes',action='store_true')
parser.add_argument('--bags',type=int,default=1)
parser.add_argument('--reader-folds',type=Path)
args=parser.parse_args()
score_file=args.score_file or (here/'judge-scores.json' if args.judge_scores else None)
judgments=json.loads(score_file.read_text()) if score_file else {}
train,test=[read(data/f'{s}.csv') for s in ('train','test')]
q=pd.concat([train,test])
gold=score.load_gold([str(data/'train.csv')])
groups=read(data/'train_groups.csv').loc[train.index,'group'].values
def source(stem):
    return pd.concat([read(stem.parent/(stem.name+s+'.csv')) for s in ('-oof','')]).loc[q.index]
reader=[source(here/s) for s in args.readers]
conf=[json.loads((here/(s+'-confidence.json')).read_text()) for s in args.readers] if args.confidence else []
symbolic=[source(here/s) for s in ('grounded','witness','program','quantities','proof-reader')]
evidence=source(here/'grounded-support').evidence
ranks=[json.loads((here/f'{stem}-ranks.json').read_text()) for stem in ('grounded','witness')]
fixed={'choice':list('abcd'),'yesno':['yes','no'],'status':['done','promised','postponed','cancelled']}
kind=['choice','yesno','status','number','date']
special=['yes','no','promised','no_info','done','postponed','cancelled']
cor=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
def as_float(a):
    try:return float(a)
    except ValueError:return None
def near(a,b):
    v,w=as_float(a),as_float(b)
    if v is not None and w is not None:return score.correct(v,w,'number')
    return a==b
keys,xs,ys,owners=[],[],[],[]
for i,r in enumerate(q.itertuples()):
    answers=[f.answer.iat[i] for f in reader]
    base_ans=[f.answer.iat[i] for f in symbolic]
    tables=[dict(table.get(r.Index,[])) for table in ranks]
    pool=list(dict.fromkeys(answers+base_ans+list(tables[0])+list(tables[1])+fixed.get(r.answer_format,[])+['promised','no_info']))
    if args.pairwise and r.answer_format=='number':
        from value_features import midpoints
        pool=list(dict.fromkeys(pool+midpoints(answers+base_ans)))
    if judgments:
        j=judgments[r.Index]
        values=dict(zip(j['options'],j['logits']))
        ordered=sorted(values,key=values.get,reverse=True)
        pool=list(dict.fromkeys(pool+ordered))
    opts=[a for a in pool if a!='skip' and submission.valid_answer(a,r.answer_format)]
    docs=evidence.iat[i].split()
    ages=[(pd.Timestamp(r.asked_at)-pd.Timestamp(cor.at[int(j),'date'])).days for j in docs]
    assert all(v>=0 for v in ages)
    if args.pairwise:
        from value_features import attributes
        attr=attributes(r,[cor.loc[int(j)] for j in docs],answers+base_ans)
    if args.citation_votes:
        from citation_votes import citation_features
        citation=citation_features(r,[t.evidence.iat[i].split() for t in reader],cor)
    tokens=r.question.lower()
    feats=[];target=[]
    for a in opts:
        votes=np.array([near(a,s) for s in answers],dtype='f')
        symbolic_votes=np.array([near(a,s) for s in base_ans],dtype='f')
        f=[*votes,*symbolic_votes,votes.sum(),symbolic_votes.sum(),len(set(answers)),
           *(a==s for s in special),*(r.answer_format==s for s in kind),
           *(t in tokens for t in ('между','на сколько','во сколько','прош','после','раньше','измен','полных')),
           len(tokens),min(ages,default=800),np.median(ages) if ages else 800,len(opts)]
        for t in tables:
            f.extend([t.get(a,-15),list(t).index(a) if a in t else 15,max(t.values(),default=0)-t.get(a,-15)])
        for v,frame in zip(votes,reader):
            ev=frame.evidence.iat[i].split()
            f.extend([v*(ev[:1]==docs[:1]),v*len(set(ev[:3])&set(docs[:3]))])
        v=as_float(a)
        f.extend([np.log1p(abs(v)) if v is not None else 0,v is not None and int(v)==v])
        if args.pairwise:f.extend(attr(a))
        if args.citation_votes:f.extend(citation(a,votes))
        if conf:
            for k,table in enumerate(conf):
                entry=table[r.Index]
                f.extend([entry['confidence'],entry['margin'],votes[k]*entry['confidence'],votes[k]*entry['margin']])
        if judgments:
            equivalents=[values[k] for k in ordered if near(a,k)]
            best=max(equivalents,default=-24.)
            f.extend([a in values,best,best-values[ordered[0]] if ordered else 0.,next((k for k,v in enumerate(ordered) if near(a,v)),20)])
        feats.append(f)
        if i<len(train):target.append(near(a,r.answer))
    keys.append(opts);xs.append(np.array(feats,dtype='f'));ys.append(target)
emb=np.load(base/'e5-vectors.npy',mmap_mode='r')[:len(q)]
vector=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,sublinear_tf=True,dtype=np.float32)
vector.fit(train.question)
z=vector.transform(q.question)
similarity=.5*(emb@emb[:len(train)].T)+.5*(z@z[:len(train)].T).toarray()
types=q.answer_format.values
levels=np.array([{'light':0,'medium':1,'heavy':2}[v] for v in train.level])
expert_correct=np.array([[near(f.answer.iat[i],train.answer.iat[i]) for f in reader+symbolic] for i in range(len(train))])
def features(i,fit):
    pool=fit[types[fit]==types[i]]
    if i<len(train):pool=pool[groups[pool]!=groups[i]]
    sim=similarity[i,pool]+.15*((q.unit.iloc[pool].values==q.unit.iat[i])&bool(q.unit.iat[i]))
    pick=np.argsort(-sim,kind='stable')[:32]
    idx=pool[pick]
    w=softmax(11*sim[pick])
    level=w@np.eye(3)[levels[idx]]
    experts=w@expert_correct[idx]
    prior=[]
    for a,x in zip(keys[i],xs[i]):
        votes=x[:len(experts)]
        prior.append([*level,votes@experts,*list(votes*experts),
                      w@np.array([near(a,v) for v in train.answer.iloc[idx]])])
    return np.column_stack([xs[i],prior]).astype('f')
if args.reader_folds:
    from split_by_ids import reader_folds
    folds=reader_folds(train,groups,args.reader_folds)
else:
    folds=list(GroupKFold(4).split(train,groups=groups))
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
answer=['']*len(q)
for fit,held in folds:
    bags=[fit]
    if args.bags!=1:
        from story_bags import story_bags
        bags=story_bags(fit,groups,args.bags)
    training={i:features(i,fit) for i in fit}
    test_x=[features(i,fit) for i in held]
    sums=[np.zeros(len(x)) for x in test_x]
    for sample in bags:
        x=np.vstack([training[i] for i in sample])
        y=np.concatenate([ys[i] for i in sample])
        w=np.concatenate([np.full(len(keys[i]),np.sqrt(gold[i]['_w'])/np.sqrt(len(keys[i]))) for i in sample])
        model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,min_samples_leaf=35,l2_regularization=7,random_state=42)
        model.fit(x,y,sample_weight=w)
        prob=model.predict_proba(np.vstack(test_x))[:,1]
        chunks=np.split(prob,np.cumsum(list(map(len,test_x)))[:-1])
        if args.pairwise:
            from catboost import CatBoostRanker,Pool
            from scipy.special import logit
            active=[i for i in sample if any(ys[i]) and not all(ys[i])]
            owners=np.repeat(active,[len(ys[i]) for i in active])
            gain=np.array([1.5 if gold[i]['answer']=='no_info' else
                           1.05 if set(map(int,evidence.iat[i].split()))&set(gold[i]['_G']) else .7 for i in active])
            group_weights=np.repeat(gain*np.sqrt([gold[i]['_w'] for i in active]),[len(ys[i]) for i in active])
            ranking=CatBoostRanker(loss_function='PairLogit:max_pairs=150',iterations=330,depth=5,
                                   learning_rate=.055,l2_leaf_reg=6,random_seed=42,thread_count=2,
                                   allow_writing_files=False,verbose=False)
            ranking.fit(Pool(np.vstack([training[i] for i in active]),label=np.concatenate([ys[i] for i in active]),
                             group_id=owners,group_weight=group_weights))
            contrast=np.split(ranking.predict(np.vstack(test_x)),np.cumsum(list(map(len,test_x)))[:-1])
            chunks=[.5*logit(p.clip(1e-6,1-1e-6))+.5*r for p,r in zip(chunks,contrast)]
        for total,chunk in zip(sums,chunks):
            total+=chunk
    for i,p in zip(held,sums):
        answer[i]=keys[i][p.argmax()]
pred=pd.DataFrame({'answer':answer,'evidence':evidence},index=q.index)
for subset,s in [(train,'-oof'),(test,'')]:
    pred.loc[subset.index].to_csv(here/(args.stage+s+'.csv'))
if (here/'previous-235-oof.csv').exists():
    compare(here/'previous-235-oof.csv',here/(args.stage+'-oof.csv'))

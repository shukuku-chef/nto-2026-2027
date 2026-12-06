"""Combine retrieved lists and rank posts that support the proposed answer."""
import argparse
from datetime import date
import json
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from compare import read, compare
here=Path(__file__).resolve().parent
data=here/'data'
sys.path.insert(0,str(data))
import score

parser=argparse.ArgumentParser()
parser.add_argument('answers',type=Path)
parser.add_argument('output')
parser.add_argument('--reader-evidence',type=Path)
parser.add_argument('--supporting-views',type=Path,nargs='+')
parser.add_argument('--semantic-scores',type=Path)
parser.add_argument('--planned-lists',type=Path)
parser.add_argument('--passage-lists',type=Path)
parser.add_argument('--dated-lists',type=Path,help='Rerank only questions with a date-based search list')
parser.add_argument('--score-output',type=Path)
parser.add_argument('--rank-docs',action='store_true')
parser.add_argument('--bags',type=int,default=1)
parser.add_argument('--metric-weights',action='store_true')
parser.add_argument('--reader-folds',type=Path)
args=parser.parse_args()

def get(stem):
    return pd.concat([read(stem.parent/(stem.name+s+'.csv')) for s in ('-oof','')]).loc[q.index]

train,test=[read(data/f'{part}.csv') for part in ('train','test')]
q=pd.concat([train,test])
base=here.parent
dense=base.parent/'cloud-kaggle'/'2b'
stems=[dense/'dense-tuned',dense/'cross',base/'colab'/'hybrid',here/'timeline',here/'clauses',base/'late']
if args.reader_evidence: stems.append(args.reader_evidence)
if args.rank_docs:
    from evidence_rank import extra_features,fit_ranker,combine
    stems.extend([here/'proof-reader',here/'program'])
pred=get(args.answers)
tables=[get(stem) for stem in stems]
views=[get(stem) for stem in args.supporting_views or []]
retr=[t.evidence for t in tables+views]
cor=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
rows={int(doc):i for i,doc in enumerate(cor.index)}
vectors=np.load(base/'e5-vectors.npy',mmap_mode='r')
gold=score.load_gold([str(data/'train.csv')])
def terms(text):
    return {w[:5] for w in re.findall(r'\w{3,}',text.lower().replace('ё','е'))}
semantic={}
if args.semantic_scores:
    semantic={r['qid']:r['scores'] for r in map(json.loads,args.semantic_scores.read_text().splitlines())}
    assert semantic.keys()==set(q.index)
extra_lists=[]
for path in (args.planned_lists,args.passage_lists):
    if path:
        entries=json.loads(path.read_text())
        assert entries.keys()==set(q.index)
        extra_lists.append(entries)
dated={}
if args.dated_lists:
    from dated_search import evidence_features
    dated=json.loads(args.dated_lists.read_text())
    assert set(dated)<=set(q.index)
xs,ids,ys,rrf=[],[],[],[]
for i,r in enumerate(q.itertuples()):
    rankings=[s.iat[i].split() for s in retr]
    pool=list(dict.fromkeys(j for ranking in rankings for j in ranking))
    if semantic:pool=list(dict.fromkeys([*pool,*semantic[r.Index]]))
    for entries in extra_lists:
        entry=entries[r.Index]
        extra=list(map(str,entry['rank'][:24]))
        pool=list(dict.fromkeys([*pool,*extra]))
    if args.dated_lists:
        dated_entry=dated.get(r.Index)
        temporal=[str(v[0]) for v in dated_entry['rank'][:22]] if dated_entry else []
        pool=list(dict.fromkeys([*pool,*pred.evidence.iat[i].split(),*temporal]))
    ids.append(pool)
    if not pool:
        xs.append(None)
        rrf.append(np.array([]))
        ys.append([])
        continue
    days=np.array([(date.fromisoformat(r.asked_at)-pd.Timestamp(cor.at[int(j),'date']).date()).days for j in pool])
    assert days.min()>=0
    ranks=np.array([[ls.index(j)+1 if j in ls else 12 for ls in rankings] for j in pool])
    vote=np.where(ranks<=5,1/(1.5+ranks),0)
    # The best individual retriever receives two votes.
    fusion=vote.sum(1)+vote[:,0]
    rrf.append(fusion)
    ix=[rows[int(j)] for j in pool]
    v=vectors[np.array(ix)+len(q)]
    similarity=v@v.T
    np.fill_diagonal(similarity,0)
    strength=similarity*fusion[None,:]
    delta=np.abs(days[:,None]-days[None,:])
    a=pred.answer.iat[i]
    fmt=r.answer_format
    if fmt=='choice' and a in list('abcd'):
        opts=json.loads(r.options)
        mention=opts[ord(a)-97][2:] if len(opts)>ord(a)-97 else ''
    else: mention=''
    answer_terms=terms(mention)
    qt=terms(r.question)
    proper=terms(' '.join(re.findall(r'\b[А-ЯЁ][а-яё]{2,}',r.question)))
    post_features=[]
    for j in pool:
        text=cor.at[int(j),'text'].lower()
        t=terms(text)
        exact=bool(re.search(r'(?<!\d)'+re.escape(a)+r'(?!\d)',text.replace(',','.')))
        cue=[float(bool(re.search(p,text))) for p in ('заплан|планир','состоял|прош[её]л','перен[её]с|перенос','отмен','откры','заверш','начал','планиру|намеч','не будет|не смог')]
        post_features.append([exact,len(t&qt),len(t&proper),len(t&answer_terms),len(t),len(text),
                              len(qt&terms(text[:150])),*cue])
    feats=[*ranks.T,*(vote.T),fusion,(ranks<=5).sum(1),ranks.min(1),
           days,np.log1p(days),v@vectors[i],strength.max(1),strength.mean(1),
           (strength*np.exp(-delta/15)).max(1),similarity.max(1)]
    feats += [np.full(len(pool),fmt==f) for f in ('number','choice','status','yesno','date')]
    feats += [np.full(len(pool),a==s) for s in ('done','promised','postponed','cancelled','yes','no','no_info')]
    if semantic:
        table=semantic[r.Index]
        values=np.array([table.get(j,[-25.,-25.]) for j in pool])
        feats.extend([*values.T,values.mean(1),values.min(1),*(values-values.max(0)).T])
    for entries in extra_lists:
        entry=entries[r.Index]
        extra=list(map(str,entry['rank'][:24]))
        rank={p:i for i,p in enumerate(extra)}
        query_lists=[set(map(str,rows[:12])) for rows in entry['lists']]
        feats.extend([np.array([rank.get(p,60) for p in pool]),
                      np.array([sum(p in ls for ls in query_lists) for p in pool]),
                      np.array([p in query_lists[0] for p in pool])])
    if views:
        agree=np.array([score.correct(score.norm(a,fmt)[0],score.norm(t.answer.iat[i],fmt)[0],fmt) for t in views])
        supporting=vote[:,-len(views):]*agree
        feats.extend([*supporting.T,supporting.sum(1),supporting.max(1)])
    xs.append(np.column_stack([*feats,*np.array(post_features).T]).astype('f'))
    if args.rank_docs or args.dated_lists:
        docs=cor.loc[list(map(int,pool))]
    if args.rank_docs:
        xs[-1]=np.column_stack([xs[-1],extra_features(docs,r.question,a,days)])
    if args.dated_lists:
        xs[-1]=np.column_stack([xs[-1],evidence_features(docs,dated_entry)])
    ys.append(np.isin(list(map(int,pool)),gold[i]['_G']) if i<len(train) else [])
weights=None
if args.metric_weights:
    weights=[]
    for i,item in enumerate(gold):
        fmt=item['answer_format']
        correct=score.correct(score.norm(pred.answer.iat[i],fmt)[0],score.norm(item['answer'],fmt)[0],fmt)
        reward=.30+.35*(correct and item['answer']!='no_info')
        weights.append(item['_w']*reward/min(5,max(1,len(item['_G']))))
    weights=np.array(weights)
    weights/=weights.mean()
groups=read(data/'train_groups.csv').loc[train.index,'group']
if args.reader_folds:
    from split_by_ids import reader_folds
    folds=reader_folds(train,groups,args.reader_folds)
else:
    folds=list(GroupKFold(4).split(train,groups=groups))
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
evidence=pred.evidence.tolist() if args.dated_lists else ['']*len(q)
selected_scores={}
for fit,held in folds:
    bags=[fit]
    if args.bags!=1:
        from story_bags import story_bags
        bags=story_bags(fit,groups,args.bags)
    sums={i:np.zeros(len(ids[i])) for i in held if not args.dated_lists or q.index[i] in dated}
    for sample in bags:
        rows=[i for i in sample if xs[i] is not None]
        clf=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=9,min_samples_leaf=40,
                                            l2_regularization=7,random_state=42)
        doc_weights=None if weights is None else np.repeat(weights[rows],[len(ys[i]) for i in rows])
        clf.fit(np.vstack([xs[i] for i in rows]),np.concatenate([ys[i] for i in rows]),sample_weight=doc_weights)
        if args.rank_docs:ranker=fit_ranker(xs,ys,sample,gold,weights)
        for i in sums:
            if not ids[i]: continue
            p=clf.predict_proba(xs[i])[:,1]
            s=.8*p+.2*rrf[i]/max(rrf[i].max(),1e-8)
            if args.rank_docs:s=combine(s,ranker,xs[i])
            sums[i]+=s
    for i,s in sums.items():
        if not len(s):continue
        chosen=np.argsort(-s,kind='stable')[:5]
        evidence[i]=' '.join(ids[i][j] for j in chosen)
        if args.score_output:
            order=np.argsort(-s,kind='stable')[:30]
            selected_scores[q.index[i]]={ids[i][j]:float(s[j])/len(bags) for j in order}
pred.evidence=evidence
for part,s in [(train,'-oof'),(test,'')]:
    pred.loc[part.index].to_csv(here/(args.output+s+'.csv'))
if args.score_output:
    args.score_output.write_text(json.dumps(selected_scores))
compare(args.answers.parent/(args.answers.name+'-oof.csv'),here/(args.output+'-oof.csv'))

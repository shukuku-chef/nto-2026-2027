"""Find the first archive publication that says what a question describes."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold

from compare import compare, read, score
from dated_search import terms, top


FIRST = re.compile(r'\b(?:впервые|в\s+первый\s+раз|первое\s+(?:сообщени|упоминани)|первый\s+пост)')
REPORT = re.compile(r'написал|сообщ|упомин|архив|новост|объявлен|пост\b|публикац|рассказ|назвал')
PLAN = re.compile(r'план|обещ|должн|собира|проект|назнач|будет|решил')
CONFIRM = re.compile(r'откры|состоял|прош[её]л|запуст|заверш|заработ|начал')


def for_report(q):
    text=q.question.lower()
    return q.answer_format=='date' and FIRST.search(text) and REPORT.search(text)


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--near-duplicates',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    train,test=[read(root/'data'/f'{s}.csv') for s in ('train','test')]
    q=pd.concat([train,test])
    groups=read(root/'data/train_groups.csv').loc[train.index,'group']
    gold={r['id']:r for r in score.load_gold([str(root/'data/train.csv')])}
    best=pd.concat([read(root/f'numeric-archive{s}.csv') for s in ('-oof','')])
    posts=pd.read_parquet(root/'data/corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
    days=pd.to_datetime(posts.date).to_numpy(dtype='datetime64[D]')
    vectors=np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
    assert len(vectors)==len(q)+len(posts)
    docs=vectors[len(q):]
    prior=[json.loads((root/'checks'/name).read_text()) for name in
            ('planned-search-lists.json','passage-search-lists.json')]
    items=[(i,r) for i,r in enumerate(q.itertuples()) if for_report(r)]
    enc=TfidfVectorizer(analyzer=terms,min_df=3,dtype=np.float32,sublinear_tf=True)
    lexical_docs=enc.fit_transform(posts.text.fillna(''))
    clean=[FIRST.sub(' ',REPORT.sub(' ',r.question.lower())) for _,r in items]
    queries=enc.transform(clean)
    cached={}
    earlier_reports={}
    n_recall=0
    n_base=0
    for (i,r),query,cleaned in zip(items,queries,clean):
        qid=r.Index
        old=best.loc[qid]
        older_ids=old.evidence.split()
        old_ix=posts.index.get_indexer(list(map(int,older_ids)))
        limit=np.datetime64(r.asked_at,'D')
        available=np.flatnonzero(days<=limit)
        assert np.all(old_ix>=0) and np.all(days[old_ix]<=limit)
        semantic=docs@vectors[i]
        lexical=(lexical_docs@query.T).toarray().ravel()
        if len(old_ix):
            topic=docs[old_ix[:3]].mean(0)
            topic/=max(.001,np.linalg.norm(topic))
            related=docs@topic
        else:
            related=semantic
        combined=.57*semantic+.30*lexical+.13*related
        head=top(combined,available,26)
        dates=[np.datetime64(old.answer,'D')] if score.norm(old.answer,'date')[1] and old.answer not in score.SPECIAL else []
        if not dates:
            dates=[days[head[0]]]
        earlier=available[days[available]<dates[0]]
        remote=available[days[available]<dates[0]-np.timedelta64(30,'D')]
        ranks=(head,top(.45*lexical+.55*semantic,earlier,19),top(.50*lexical+.50*related,remote,16),
               top(lexical,available,14))
        ids=[*old_ix,*posts.index.get_indexer([p for t in prior for p in t[qid]['rank'][:14]]),
             *(p for ls in ranks for p in ls)]
        ids=list(dict.fromkeys(map(int,ids)))
        references=defaultdict(list)
        stems=set(terms(cleaned))
        peak=float(combined[head[0]])
        earliest=float(min(days[p].astype('int64') for p in head[:7]))
        wants_plan=bool(PLAN.search(r.question.lower()))
        for p in ids:
            assert 0<=p<len(posts) and days[p]<=limit
            text=posts.text.iat[p].lower()
            sentence=max(re.split(r'(?<=[.!?])\s+|\n+',text),
                         key=lambda line:len(stems&set(terms(line)))/(1+len(line)/345))
            strength=float(combined[p])
            x=[semantic[p],lexical[p],related[p],strength-peak,len(stems&set(terms(sentence))),
               *(1/(1+ls.index(p)) if p in ls else 0. for ls in ranks),
               wants_plan and bool(PLAN.search(sentence)),bool(CONFIRM.search(sentence)),
               np.sign(days[p].astype('int64')-earliest)*np.log1p(abs(days[p].astype('int64')-earliest)),
               np.log1p((limit-days[p]).astype('int64')),str(posts.index[p]) in older_ids]
            references[str(days[p])].append((strength,str(posts.index[p]),x))
        if args.near_duplicates:
            same_day=[p for p in old_ix if str(days[p])==old.answer]
            older=[]
            if same_day:
                original_words=[set(terms(posts.text.iat[p])) for p in same_day]
                for p in ids:
                    if days[p]>=dates[0] or combined[p]<peak-.14:
                        continue
                    words=set(terms(posts.text.iat[p]))
                    overlap=max(len(words&s)/max(1,len(words|s)) for s in original_words)
                    if overlap>=.42 and (docs[same_day]@docs[p]).max()>=.92:
                        older.append(p)
            elif lexical[head[0]]>=.24:
                older=[p for p in head[:6] if combined[p]>=peak-.031 and lexical[p]>=.19]
            if older:
                choice=min(older,key=lambda p:(days[p],-combined[p]))
                refs=list(dict.fromkeys([str(posts.index[choice]),*older_ids]))[:5]
                earlier_reports[qid]=(str(days[choice]),' '.join(refs))
        present=references.get(old.answer,[])
        old_power,_,old_info=max(present,key=lambda item:item[0],default=(.50,'',[0.]*14))
        options=[(old.answer,old.evidence)]
        features=[[*old_info,np.log1p(len(present)),0.,0.,old.answer in score.SPECIAL,True]]
        outcomes=[0.]
        actual=gold.get(qid)
        if actual:
            n_base+=actual['answer']==old.answer
            n_recall+=actual['answer'] in references
            expected=score.score_item(actual,{'answer':old.answer,'evidence':older_ids})['s']
        for day,matches in references.items():
            if old.answer==day:
                continue
            ordered=sorted(matches,key=lambda item:item[0],reverse=True)
            if ordered[0][0]<peak-.20:
                continue
            if old.answer not in score.SPECIAL:
                diff=(np.datetime64(day,'D')-dates[0]).astype('int64')
            else:
                diff=0
            cites=list(dict.fromkeys([*(p for _,p,_ in ordered[:2]),*older_ids]))[:5]
            options.append((day,' '.join(cites)))
            features.append([*ordered[0][2],np.log1p(len(matches)),ordered[0][0]-old_power,
                             np.sign(diff)*np.log1p(abs(diff)),old.answer in score.SPECIAL,False])
            if actual:
                outcomes.append(score.score_item(actual,{'answer':day,'evidence':cites})['s']-expected)
        cached[i]=(np.asarray(features,dtype='float32'),np.asarray(outcomes),options)
    print('First-report questions',len(items),'train correct',n_base,'correct date in candidate lists',n_recall,flush=True)
    out=best.copy()
    folds=[*GroupKFold(4).split(train,groups=groups),
           (np.arange(len(train)),np.arange(len(train),len(q)))]
    for fit,held in ([] if args.near_duplicates else folds):
        keep=[i for i in fit if i in cached and len(cached[i][0])>1]
        x=np.vstack([cached[i][0] for i in keep])
        y=np.concatenate([cached[i][1] for i in keep])
        w=np.concatenate([np.full(len(cached[i][1]),np.sqrt(gold[q.index[i]]['_w'])) for i in keep])
        owners=np.repeat(np.arange(len(keep)),[len(cached[i][1]) for i in keep])
        ranker=CatBoostRanker(loss_function='PairLogit:max_pairs=45',iterations=155,depth=3,
                            learning_rate=.055,l2_leaf_reg=12,random_seed=42,thread_count=1,
                            allow_writing_files=False,verbose=False)
        ranker.fit(Pool(x,label=y,group_id=owners,group_weight=w))
        for i in held:
            if i not in cached or len(cached[i][0])<2:
                continue
            x,_,choices=cached[i]
            delta=ranker.predict(x)
            k=int(delta.argmax())
            if delta[k]-delta[0]>.30:
                out.loc[q.index[i]]=choices[k]
    for qid,report in earlier_reports.items():
        out.loc[qid]=report
    for frame,suffix in ((train,'-oof'),(test,'')):
        out.loc[frame.index].to_csv(args.output.with_name(f'{args.output.name}{suffix}.csv'))
    compare(root/'numeric-archive-oof.csv',args.output.with_name(f'{args.output.name}-oof.csv'))


if __name__=='__main__':
    run()

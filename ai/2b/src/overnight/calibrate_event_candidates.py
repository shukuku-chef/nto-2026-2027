"""Choose a duration using dates, citations and the wording of both endpoints."""
import argparse
from datetime import date
import json
from math import log1p
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from compact_pointer import events, operator
from compare import compare, read, score
from focus_grounding import stems
from numeric_archive_rank import equal
from quantities import dates as date_mentions
from split_by_ids import reader_folds


REPORT = re.compile(r'первое сообщение|новост|объявлени|сообщен|впервые|написал|публикац')
PLAN = re.compile(r'план|обещ|должн|ожида|назнач',re.I)
DONE = re.compile(r'состоял|поехал|начал|заверш|возобнов|прош[её]л|законч|заработ|откры',re.I)


def endpoint(phrase, doc, day, as_of):
    relevant=stems(phrase)
    published=date.fromisoformat(str(doc.date))
    text=doc.text.lower()
    offsets=[pos for value,pos,kind in date_mentions(text,published) if value==day and kind in (0,1,2,3)]
    if day.isoformat() in text:
        offsets.append(text.index(day.isoformat()))
    windows=[text[max(0,p-95):p+120] for p in offsets]
    local=max(windows,key=lambda s:len(stems(s)&relevant),default='')
    report=bool(REPORT.search(phrase.lower()))
    planned=bool(PLAN.search(phrase))
    publication=day==published
    jump=(day-published).days
    return [len(stems(text)&relevant)/max(1,len(relevant)),len(stems(local)&relevant)/max(1,len(relevant)),
            len(stems(text[:170])&relevant)/max(1,len(relevant)),len(offsets),publication,report==publication,
            planned,bool(PLAN.search(local)),bool(DONE.search(local)),np.sign(jump)*log1p(abs(jump)),
            log1p((as_of-published).days),day>as_of]


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('catalogue',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    train,test=[read(root/'data'/f'{name}.csv') for name in ('train','test')]
    q=pd.concat([train,test])
    groups=read(root/'data/train_groups.csv').loc[train.index,'group']
    base=pd.concat([read(root/f'numeric-archive{s}.csv') for s in ('-oof','')])
    gold={r['id']:r for r in score.load_gold([str(root/'data/train.csv')])}
    posts=pd.read_parquet(root/'data/corpus.parquet',columns=['date','post_id','text','channel']).set_index('post_id')
    catalogue=json.loads(args.catalogue.read_text())
    oracle=0.
    for qid,item in gold.items():
        prior=base.loc[qid]
        approved=[dict(answer=prior.answer,evidence=prior.evidence.split())]
        approved.extend(catalogue.get(qid,[]))
        oracle+=item['_w']*max(score.score_item(item,choice)['s'] for choice in approved)
    print('Catalogue ceiling for the full score',100*oracle/sum(g['_w'] for g in gold.values()),flush=True)
    table={}
    for qid,options in catalogue.items():
        query=q.loc[qid]
        op=operator(query.unit)
        if not op or not any(option['pair'] for option in options):
            continue
        asked=date.fromisoformat(query.asked_at)
        scope=events(query.question)
        previous=base.loc[qid]
        old_ids=previous.evidence.split()
        old_value=score.norm(previous.answer,'number')[0]
        data=[]
        for rank,option in enumerate(options):
            pair=option['pair']
            if not pair:
                continue
            left,right=pair
            cited=posts.loc[pair]
            assert all(str(t)<=query.asked_at for t in cited.date)
            days=[date.fromisoformat(str(x)) for x in option.get('dates',cited.date)]
            features=[endpoint(role,post,d,asked) for role,(_,post),d in zip(scope,cited.iterrows(),days)]
            distance=(days[1]-days[0]).days
            guess=float(option['answer'])
            change=guess-old_value if isinstance(old_value,float) else 0.
            refs=' '.join(map(str,option['evidence']))
            proof=option['evidence']
            vector=[*features[0],*features[1],1/(1+rank),scope[0]==scope[1],op=='days',op=='months',
                    'dates' in option,np.sign(change)*log1p(abs(change)),log1p(abs(distance)),
                    cited.channel.iloc[0]==cited.channel.iloc[1],left==right,
                    sum(str(d) in old_ids for d in pair),len(set(map(str,proof))&set(old_ids))]
            data.append((option['answer'],refs,np.asarray(vector,dtype='float32')))
        baseline=next((v for a,_,v in data if equal(a,previous.answer)),None)
        rows=[]
        for value,sources,vector in data:
            if equal(value,previous.answer):
                continue
            anchor=baseline if baseline is not None else np.zeros(len(vector),dtype='float32')
            features=np.r_[vector,anchor,vector-anchor,baseline is not None]
            target=None
            if qid in gold:
                item=gold[qid]
                prior=score.score_item(item,{'answer':previous.answer,'evidence':old_ids})['s']
                target=score.score_item(item,{'answer':value,'evidence':sources.split()})['s']-prior
            rows.append((features,target,value,sources))
        if rows:
            table[qid]=rows
    response=base.copy()
    folds=reader_folds(train,groups,root/'kaggle/four-output')
    folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
    for fit,held in folds:
        eligible=[name for name in q.index[fit] if name in table]
        x=np.vstack([row[0] for name in eligible for row in table[name]])
        y=np.asarray([row[1] for name in eligible for row in table[name]])
        weights=np.asarray([np.sqrt(gold[name]['_w'])/len(table[name]) for name in eligible for row in table[name]])
        weights/=weights.mean()
        scale=StandardScaler().fit(x)
        linear=Ridge(alpha=85).fit(scale.transform(x),y,sample_weight=weights)
        trees=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=6,min_samples_leaf=55,
                        l2_regularization=10,random_state=42).fit(x,y,sample_weight=weights)
        for name in q.index[held]:
            if name not in table:
                continue
            choices=table[name]
            x=np.vstack([row[0] for row in choices])
            gain=.6*linear.predict(scale.transform(x))+.4*trees.predict(x)
            j=int(gain.argmax())
            if gain[j]>.12:
                response.loc[name]=choices[j][2:]
    for frame,suffix in ((train,'-oof'),(test,'')):
        response.loc[frame.index].to_csv(args.output.with_name(f'{args.output.name}{suffix}.csv'))
    print('Duration questions with competing options',len(table),flush=True)
    compare(root/'numeric-archive-oof.csv',args.output.with_name(f'{args.output.name}-oof.csv'))


if __name__=='__main__':
    run()

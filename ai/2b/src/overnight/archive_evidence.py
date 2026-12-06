"""Rerank archive sources with answer support and channel-level calibration."""
import argparse
from datetime import date
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from compare import compare, read, score
from dated_search import anchors
from focus_grounding import proof_score, stems


FORMATS=('number','date','yesno','choice','status')
CUES=[re.compile(s) for s in (r'не\s+(?:будет|был|состоял|можно)|отмен|закры|приостанов',
        r'состоится|откроется|планиру|намеч|ожида|назнач',
        r'открыли|состоял|заверш|запустили|заработал|возобнов',
        r'перен[её]с|отлож|перенос|сдвинул')]


def priors(cases,fit,story):
    full={}
    by_story={}
    for i in fit:
        case=cases[i]
        local=by_story.setdefault(story[i],{})
        for origin,fmt,target in zip(case['channels'],case['formats'],case['y']):
            for key in ((origin,-1),(origin,fmt),(-1,fmt)):
                for counts in (full,local):
                    v=counts.setdefault(key,[0,0])
                    v[0]+=1
                    v[1]+=target

    def features(i):
        case=cases[i]
        local=by_story.get(story[i],{}) if i<len(story) else {}
        rows=[]
        for origin,fmt in zip(case['channels'],case['formats']):
            row=[]
            for key,strength in (((origin,-1),48),((origin,fmt),35),((-1,fmt),60)):
                n,y=full.get(key,(0,0))
                dn,dy=local.get(key,(0,0))
                row.extend([(y-dy+.12*strength)/(n-dn+strength),np.log1p(n-dn)])
            rows.append(row)
        return np.column_stack([case['features'],np.asarray(rows,dtype='float32')])

    return features


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--base',type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    train,test=[read(root/'data'/f'{name}.csv') for name in ('train','test')]
    questions=pd.concat([train,test])
    story=read(root/'data/train_groups.csv').loc[train.index,'group'].to_numpy()
    prefix=args.base or root/'numeric-archive'
    base=pd.concat([read(prefix.with_name(f'{prefix.name}{s}.csv')) for s in ('-oof','')])
    gold={r['id']:r for r in score.load_gold([str(root/'data/train.csv')])}
    posts=pd.read_parquet(root/'data/corpus.parquet').set_index('post_id')
    channels=pd.Categorical(posts.channel).codes
    vectors=np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
    rankings=json.loads((root/'checks/passage-support-scores.json').read_text())
    durations=[json.loads((root/f'{name}.json').read_text()) for name in
               ('interval-proposals','linked-intervals','duration-posterior')]

    def build(i,q):
        qid=q.Index
        entry=base.loc[qid]
        earlier=entry.evidence.split()
        ranked=rankings.get(qid,{})
        refs=list(dict.fromkeys([*earlier,*ranked]))
        positions=posts.index.get_indexer(list(map(int,refs)))
        assert np.all(positions>=0)
        articles=posts.iloc[positions]
        asked=date.fromisoformat(q.asked_at)
        requested,_=anchors(q.question.lower(),asked)
        kind=FORMATS.index(q.answer_format)
        packet=dict(question=q.question,unit=q.unit,format=q.answer_format,date=q.asked_at)
        query=stems(q.question)
        agreement=interval_support(durations,qid,entry.answer) if kind==0 else {}
        similarity=vectors[len(questions)+positions]@vectors[i]
        feature=[]
        scores=[]
        for pid, row, sem in zip(refs,articles.itertuples(),similarity):
            published=date.fromisoformat(str(row.date))
            age=(asked-published).days
            assert age>=0
            old_rank=1/(1+earlier.index(pid)) if pid in earlier else 0.
            p=ranked.get(pid,.39+.12*old_rank)
            scores.append(p+.045*old_rank)
            snippets=re.split(r'(?<=[.!?])\s+|\n+',row.text.lower())
            around=max(snippets,key=lambda s:len(stems(s)&query)/(1+len(s)/330))
            merit=0.
            if kind in (0,1) and entry.answer not in score.SPECIAL:
                merit=proof_score(entry.answer,packet,[{'date':str(row.date),'text':row.text}])
            recent=min(((published-d).days for d in requested),key=abs,default=-10000)
            feature.append([sem,old_rank,len(query&stems(row.text)),len(query&stems(around)),
                            np.log1p(age),recent>-10000,np.exp(-abs(recent)/45),recent>=0,
                            merit,agreement.get(pid,0),len(row.text),*[(kind==j) for j in range(len(FORMATS))],
                            entry.answer in score.SPECIAL,*[bool(rx.search(around)) for rx in CUES]])
        expected=set(map(str,gold[qid]['_G'])) if qid in gold else set()
        return dict(refs=refs,earlier=earlier,features=np.asarray(feature,dtype='float32'),
                    channels=channels[positions],formats=np.full(len(refs),kind),
                    y=np.asarray([int(p in expected) for p in refs]),p=np.asarray(scores))

    cases=[build(i,q) for i,q in enumerate(questions.itertuples())]
    out=base.copy()
    folds=[*GroupKFold(4).split(train,groups=story),
           (np.arange(len(train)),np.arange(len(train),len(questions)))]
    for fit,held in folds:
        fit=[i for i in fit if cases[i]['refs']]
        features=priors(cases,fit,story)
        x=np.vstack([features(i) for i in fit])
        y=np.concatenate([cases[i]['y'] for i in fit])
        w=np.concatenate([np.full(len(cases[i]['y']),np.sqrt(gold[questions.index[i]]['_w'])) for i in fit])
        model=HistGradientBoostingClassifier(max_iter=135,max_leaf_nodes=13,min_samples_leaf=55,
                    l2_regularization=10,random_state=42)
        model.fit(x,y,sample_weight=w)
        for i in held:
            row=cases[i]
            refs=row['refs']
            if not refs or out.at[questions.index[i],'answer']=='no_info':
                continue
            p=model.predict_proba(features(i))[:,1]
            combined=.62*row['p']+.38*p
            pick=[refs[j] for j in np.argsort(-combined,kind='stable')[:5]]
            old=row['earlier']
            gain=sum(combined[refs.index(d)]/(1+k) for k,d in enumerate(pick))
            gain-=sum(combined[refs.index(d)]/(1+k) for k,d in enumerate(old))
            if gain>.025:
                out.at[questions.index[i],'evidence']=' '.join(pick)
    for frame,suffix in ((train,'-oof'),(test,'')):
        out.loc[frame.index].to_csv(args.output.with_name(f'{args.output.name}{suffix}.csv'))
    compare(prefix.with_name(f'{prefix.name}-oof.csv'),args.output.with_name(f'{args.output.name}-oof.csv'))


def interval_support(tables,qid,answer):
    value=score.norm(answer,'number')[0]
    result={}
    for table in tables:
        for a,(_,left,right) in table.get(qid,{}).items():
            if score.correct(score.norm(a,'number')[0],value,'number'):
                for p in map(str,(left,right)):
                    result[p]=result.get(p,0)+1
    return result


if __name__=='__main__':
    run()

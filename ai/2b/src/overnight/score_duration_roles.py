"""Learn start and end dates separately from the checked training formulas."""
import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from calibrate_event_candidates import endpoint
from calculation_proof import published_date
from compact_pointer import events, operator
from compare import compare, read, score
from numeric_archive_rank import equal
from split_by_ids import reader_folds


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('catalogue',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    train,test=[read(root/'data'/f'{name}.csv') for name in ('train','test')]
    questions=pd.concat([train,test])
    groups=read(root/'data/train_groups.csv').loc[train.index,'group']
    base=pd.concat([read(root/f'numeric-archive{s}.csv') for s in ('-oof','')])
    gold={r['id']:r for r in score.load_gold([str(root/'data/train.csv')])}
    choices=json.loads(args.catalogue.read_text())
    formulas=json.loads((root/'program-targets-train.json').read_text())
    posts=pd.read_parquet(root/'data/corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
    prepared={}
    for qid,options in choices.items():
        row=questions.loc[qid]
        op=operator(row.unit)
        if not op or not any(c['pair'] for c in options):
            continue
        asked=date.fromisoformat(row.asked_at)
        left,right=events(row.question)
        old_ids=set(map(int,base.at[qid,'evidence'].split()))
        all_ends=[{},{}]
        paired=[]
        for rank,option in enumerate(options):
            if not option['pair']:
                continue
            ids=option['pair']
            when=option.get('dates') or [str(posts.at[p,'date']) for p in ids]
            candidate=tuple(zip(ids,when))
            paired.append((rank,option,candidate))
            for side,(phrase,(pid,printed)) in enumerate(zip((left,right),candidate)):
                key=(pid,printed)
                doc=posts.loc[pid]
                assert str(doc.date)<=row.asked_at
                if key not in all_ends[side]:
                    all_ends[side][key]=[*endpoint(phrase,doc,date.fromisoformat(printed),asked),
                                          1/(rank+1),pid in old_ids,side==0,op=='days',op=='months']
        truth=[set(),set()]
        for formula in formulas.get(qid,[]):
            if formula['op']!=op or len(formula['posts'])!=2:
                continue
            refs=set(gold[qid]['_G'])
            for side,(pid,printed) in enumerate(zip(formula['posts'],formula['args'])):
                doc=posts.loc[pid]
                if pid in refs and published_date(printed,{}, {pid:{'date':str(doc.date),'text':doc.text}}):
                    truth[side].add((pid,printed))
        prepared[qid]=(all_ends,paired,truth)

    result=base.copy()
    folds=reader_folds(train,groups,root/'kaggle/four-output')
    folds.append((np.arange(len(train)),np.arange(len(train),len(questions))))
    for fit,held in folds:
        x,y,w=[],[],[]
        used=0
        for qid in questions.index[fit]:
            if qid not in prepared:
                continue
            ends,_,correct=prepared[qid]
            for side in range(2):
                pool=ends[side]
                eligible=correct[side]&pool.keys()
                if not eligible or len(eligible)==len(pool):
                    continue
                used+=1
                for key,features in pool.items():
                    x.append(features)
                    y.append(key in eligible)
                    w.append(np.sqrt(gold[qid]['_w'])/len(pool))
        scale=StandardScaler().fit(x)
        model=LogisticRegression(C=.7,max_iter=400,class_weight='balanced',random_state=42)
        model.fit(scale.transform(x),y,sample_weight=np.asarray(w)/np.mean(w))
        print('Training endpoint groups',used,flush=True)
        for qid in questions.index[held]:
            if qid not in prepared:
                continue
            ends,options,_=prepared[qid]
            if not all(ends):
                continue
            probabilities=[]
            for side in range(2):
                table=ends[side]
                logits=model.decision_function(scale.transform(list(table.values())))
                p=np.exp(logits-logits.max())
                probabilities.append(dict(zip(table,p/p.sum())))
            nominal=base.at[qid,'answer']
            raw=[]
            for rank,option,(a,b) in options:
                p=probabilities[0][a]*probabilities[1][b]
                raw.append(p*(1.+.6/(rank+1)))
            p=np.asarray(raw)
            if not p.sum():
                continue
            p/=p.sum()
            i=int(p.argmax())
            _,option,_=options[i]
            incumbent=sum(a for a,(_,candidate,_) in zip(p,options) if equal(candidate['answer'],nominal))
            if not equal(option['answer'],nominal) and p[i]>=.31 and p[i]-incumbent>=.18:
                result.loc[qid]=[option['answer'],' '.join(map(str,option['evidence']))]
    for frame,suffix in ((train,'-oof'),(test,'')):
        result.loc[frame.index].to_csv(args.output.with_name(f'{args.output.name}{suffix}.csv'))
    compare(root/'numeric-archive-oof.csv',args.output.with_name(f'{args.output.name}-oof.csv'))


if __name__=='__main__':
    run()

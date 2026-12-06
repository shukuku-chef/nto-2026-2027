"""Select numbers using the relative ranks and sources of the archive readers."""
import argparse
from collections import Counter
import json
from math import isfinite, log1p
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from compare import compare, read, score
from split_by_ids import reader_folds
from value_features import attributes


def key(text):
    n,valid=score.norm(text,'number')
    if valid and isinstance(n,float) and isfinite(n):
        return format(n,'.11g')
    if n in score.SPECIAL:
        return n


def equal(a,b):
    return score.correct(score.norm(a,'number')[0],score.norm(b,'number')[0],'number')


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--base',type=Path,help='CSV stem of the starting predictions')
    parser.add_argument('--extra',nargs='*',default=[],help='Additional answer and evidence predictions to compare')
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    train,test=[read(root/'data'/f'{name}.csv') for name in ('train','test')]
    questions=pd.concat([train,test])
    groups=read(root/'data/train_groups.csv').loc[train.index,'group']
    gold={r['id']:r for r in score.load_gold([str(root/'data/train.csv')])}
    names=('cloud-restricted4','cloud-restricted4-v1','cloud-restricted4-v2',
           'complete-answer-evidence','program','quantities','grounded-support','timeline',*args.extra)
    baseline=args.base or root/'clean-durations'
    stems=(baseline,*(root/name for name in names))
    readers=[pd.concat([read(p.with_name(f'{p.name}{s}.csv')) for s in ('-oof','')]) for p in stems]
    ranked={name:json.loads((root/f'{name}.json').read_text()) for name in
            ('complete-answer-scores','grounded-ranks','witness-ranks','interval-proposals',
             'linked-intervals','duration-posterior','arithmetic-hints','linked-posts')}
    posts=pd.read_parquet(root/'data/corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
    vectors=np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
    date_operation=re.compile(r'сколько (?:дней|месяцев|лет|суток)|месяцев прошло|дней прошло')
    arithmetic=re.compile(r'разниц|насколько|на сколько|в сумме|вместе|во сколько раз|в среднем')

    def build(i,row):
        qid=row.Index
        old=readers[0].loc[qid]
        guesses=[(key(t.at[qid,'answer']),t.at[qid,'evidence'].split()) for t in readers]
        likelihood=ranked['complete-answer-scores'][qid]
        logits=list(zip(likelihood['options'],likelihood['logits']))
        ground=[ranked[x].get(qid,[])[:24] for x in ('grounded-ranks','witness-ranks')]
        pairs=[list(ranked[x].get(qid,{}).items())[:28] for x in
               ('interval-proposals','linked-intervals','duration-posterior')]
        hints=[(s.partition(' (')[0],0) for s in ranked['arithmetic-hints'].get(qid,[])[:16]]
        ranked_values=[logits,*ground,*pairs,hints]
        values=list(dict.fromkeys([*(a for a,_ in guesses),*(key(a) for ls in ranked_values for a,_ in ls)]))
        values=[a for a in values if a not in (None,'skip')]
        heads=[p for _,refs in guesses for p in refs[:3]]
        docs=posts.loc[list(map(int,dict.fromkeys(heads)))]
        assert all(str(t)<=row.asked_at for t in docs.date)
        features=attributes(row,list(docs.itertuples()),[a or '' for a,_ in guesses])
        cues=row.question.lower()
        beginning,ending=ranked['linked-posts'].get(qid,[[],[]])
        before=score.score_item(gold[qid],{'answer':old.answer,'evidence':old.evidence.split()})['s'] if qid in gold else 0.
        old_value=score.norm(old.answer,'number')[0]
        old_cites=old.evidence.split()
        x,y,options=[],[],[]
        for a in values:
            if equal(a,old.answer):
                continue
            votes=[b is not None and equal(a,b) for b,_ in guesses]
            citations=Counter(p for hit,(_,refs) in zip(votes,guesses) if hit for p in refs[:3])
            rr=[next((1/(j+1) for j,(b,_) in enumerate(ls) if equal(a,b)),0.) for ls in ranked_values]
            ll=max((v-logits[0][1] for b,v in logits if equal(a,b)),default=-23.) if logits else -23.
            matches=[(ls_index,j,l,r) for ls_index,ls in enumerate(pairs) for j,(b,(_,l,r)) in enumerate(ls)
                     if equal(a,b)]
            date_features=[0.]*6
            if matches:
                _,_,left,right=min(matches,key=lambda item:(item[1],-item[0]))
                assert str(posts.at[left,'date'])<=row.asked_at and str(posts.at[right,'date'])<=row.asked_at
                loc=posts.index.get_indexer([left,right])
                similarities=vectors[len(questions)+loc]@vectors[i]
                date_features=[len(matches),*similarities,
                    1/(1+beginning.index(left)) if left in beginning else 0.,
                    1/(1+ending.index(right)) if right in ending else 0.,
                    sum(str(p) in old_cites for p in (left,right))]
                refs=list(dict.fromkeys([str(left),str(right),*citations,*old_cites]))[:5]
            else:
                refs=list(dict.fromkeys([*(p for p,_ in citations.most_common(2)),*old_cites]))[:5]
            if a=='no_info':
                refs=[]
            n=score.norm(a,'number')[0]
            magnitude=log1p(abs(n)) if isinstance(n,float) else 0.
            gap=log1p(abs(n-old_value)) if isinstance(n,float) and isinstance(old_value,float) else 9.
            x.append([bool(date_operation.search(cues)),bool(arithmetic.search(cues)),len(cues),
                      *votes,sum(votes),*rr,sum(rr),ll,max(citations.values(),default=0),
                      len(citations),len(refs),*date_features,a in score.SPECIAL,
                      magnitude,gap,*features(a),*features(old.answer)])
            if qid in gold:
                y.append(score.score_item(gold[qid],{'answer':a,'evidence':refs})['s']-before)
            options.append((a,' '.join(refs)))
        return np.array(x,dtype='float32'),np.array(y),options

    samples={i:build(i,row) for i,row in enumerate(questions.itertuples()) if row.answer_format=='number'}
    folds=reader_folds(train,groups,root/'kaggle/four-output')
    folds.append((np.arange(len(train)),np.arange(len(train),len(questions))))
    result=readers[0].copy()
    for fit,held in folds:
        subset=[i for i in fit if i in samples and len(samples[i][0])]
        x=np.vstack([samples[i][0] for i in subset])
        y=np.concatenate([samples[i][1] for i in subset])
        w=np.concatenate([np.full(len(samples[i][1]),np.sqrt(gold[questions.index[i]]['_w'])/
                                np.sqrt(len(samples[i][1]))) for i in subset])
        w/=w.mean()
        scale=StandardScaler().fit(x)
        linear=Ridge(alpha=150).fit(scale.transform(x),y,sample_weight=w)
        tree=HistGradientBoostingRegressor(max_iter=140,max_leaf_nodes=12,min_samples_leaf=55,
                        l2_regularization=9,random_state=42).fit(x,y,sample_weight=w)
        for i in held:
            if i not in samples or not len(samples[i][0]):
                continue
            x,_,options=samples[i]
            expected=.35*linear.predict(scale.transform(x))+.65*tree.predict(x)
            best=int(expected.argmax())
            if expected[best]>.10:
                result.loc[questions.index[i]]=options[best]
    for frame,suffix in ((train,'-oof'),(test,'')):
        result.loc[frame.index].to_csv(args.output.with_name(f'{args.output.name}{suffix}.csv'))
    compare(baseline.with_name(f'{baseline.name}-oof.csv'),args.output.with_name(f'{args.output.name}-oof.csv'))


if __name__=='__main__':
    run()

"""Estimate answer accuracy and evidence relevance separately on grouped folds."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from compare import compare, read, score
from focus_grounding import proof_score, stems
from split_by_ids import reader_folds


FORMATS=('date','number','choice','status','yesno')
CUES=(r'отмен|не удалось|не будет',r'напомн|по данным|сообщ',r'состоял|прош[её]л|заверш|открыли',
      r'планир|ожида|назнач|будет',r'отлож|перен[её]с|позже')
CUES=tuple(re.compile(s) for s in CUES)


def canonical(text,fmt):
    value,valid=score.norm(text,fmt)
    if not valid:
        return None
    if fmt=='number' and isinstance(value,float):
        return format(value,'.11g') if np.isfinite(value) else None
    return value


def equivalent(a,b,fmt):
    return score.correct(score.norm(a,fmt)[0],score.norm(b,fmt)[0],fmt)


def utility(p,selected,all_probs,answer):
    if answer=='skip':
        return -.175
    if answer=='no_info':
        return -.35+1.35*p
    picked=all_probs[selected]
    hit=1.-np.prod(1.-picked)
    expected_count=np.clip(all_probs.sum(),1.,5.)
    ap=np.sum(picked*(1.+np.r_[0.,picked.cumsum()[:-1]])/np.arange(1,len(picked)+1))/expected_count if len(picked) else 0.
    return -.35+p*(.70+.35*hit)+.30*ap


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('sources',type=Path)
    parser.add_argument('vectors',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    train,test=[read(root/'data'/f'{s}.csv') for s in ('train','test')]
    q=pd.concat([train,test])
    groups=read(root/'data/train_groups.csv').loc[train.index,'group']
    gold={r['id']:r for r in score.load_gold([str(root/'data/train.csv')])}
    base=pd.concat([read(root/f'numeric-archive{s}.csv') for s in ('-oof','')])
    pins=sorted(args.sources.glob('*-oof.csv'))
    sources=[base,*[pd.concat([read(path),read(path.with_name(path.name.replace('-oof','')))]) for path in pins]]
    assert all(set(s.index)==set(q.index) for s in sources)
    archive=[json.loads((root/'checks'/name).read_text()) for name in
             ('planned-search-lists.json','passage-search-lists.json')]
    numeric=json.loads((root/'numeric-candidates.json').read_text())
    logits=json.loads((root/'complete-answer-scores.json').read_text())
    posts=pd.read_parquet(root/'data/corpus.parquet',columns=['date','post_id','text','channel_type']).set_index('post_id')
    embeddings=np.load(args.vectors,mmap_mode='r')
    assert len(embeddings)==len(q)+len(posts)
    cases=[]
    for i,ques in enumerate(q.itertuples()):
        qid=ques.Index
        fmt=ques.answer_format
        info=gold.get(qid)
        query=stems(ques.question)
        plain=[(s.at[qid,'answer'],list(map(int,s.at[qid,'evidence'].split()))) for s in sources]
        catalog=numeric.get(qid,[])
        context=[source[qid]['rank'][:34] for source in archive]
        possible=list(dict.fromkeys([*(p for _,refs in plain for p in refs),
                       *(p for a in catalog for p in a['evidence']),*(p for bank in context for p in bank)]))
        ids=[p for p in possible if str(posts.at[p,'date'])<=ques.asked_at]
        loc={p:j for j,p in enumerate(ids)}
        texts=posts.loc[ids]
        positions=posts.index.get_indexer(ids)
        assert np.all(positions>=0)
        sem=embeddings[len(q)+positions]@embeddings[i]
        old=plain[0][1]
        refs=[list(j for p in l if (j:=loc.get(p)) is not None) for _,l in plain]
        initial=[loc[p] for p in old if p in loc]
        is_format=[fmt==v for v in FORMATS]
        room=np.zeros((len(ids),len(plain)),dtype='float32')
        for n,ids_for_source in enumerate(refs):
            for rank,j in enumerate(ids_for_source):
                room[j,n]=1/(1+rank)
        raw=[]
        for j,(p,post) in enumerate(texts.iterrows()):
            s=post.text.lower()
            age=(pd.Timestamp(ques.asked_at)-pd.Timestamp(post.date)).days
            statements=re.split(r'(?<=[.!?])\s+|\n+',s)
            phrase=max(statements,key=lambda t:len(stems(t)&query)/(1+len(t)/370))
            rank=[1/(1+src.index(p)) if p in src else 0. for src in context]
            raw.append([sem[j],len(stems(s)&query),len(stems(phrase)&query),len(stems(s[:150])&query),
                        np.log1p(age),len(s),*rank,room[j].sum(),*room[j],*is_format,
                        *[bool(c.search(phrase)) for c in CUES],
                        *[post.channel_type==x for x in ('СМИ','Афиша','Паблик','Блогер/политик')]])
        proof=np.array(raw,dtype='float32')
        proof_labels=np.isin(ids,info['_G']) if info else None
        proposed=[a for a,_ in plain]+[item['answer'] for item in catalog]
        options=list(dict.fromkeys(a for v in proposed if (a:=canonical(v,fmt)) is not None))
        old_answer=canonical(plain[0][0],fmt)
        assert old_answer in options
        option_features=[]
        boosts=[]
        gold_answer=score.norm(info['answer'],fmt)[0] if info else None
        scores=logits[qid]
        top_logit=max(scores['logits'],default=0.)
        packet=dict(question=ques.question,unit=ques.unit,format=fmt,date=ques.asked_at)
        for value in options:
            votes=np.asarray([equivalent(value,a,fmt) for a,_ in plain])
            support=room[:,votes].sum(axis=1)/max(1,np.count_nonzero(votes))
            arithmetic=[a for a in catalog if equivalent(value,a['answer'],fmt)]
            for trace in arithmetic:
                for j,pid in enumerate(trace['evidence'][:3]):
                    if pid in loc:
                        support[loc[pid]]+=.50/(j+1)
            mentions=[i for i in np.argsort(-support,kind='stable')[:5] if support[i]>0.]
            evidence_text=[dict(text=texts.iloc[i].text,date=str(texts.iloc[i].date)) for i in mentions]
            worth=proof_score(value,packet,evidence_text) if fmt in ('number','date') and value not in score.SPECIAL else 0.
            ll=max((v-top_logit for a,v in zip(scores['options'],scores['logits']) if equivalent(value,a,fmt)),default=-24.)
            maximum=max((sem[j] for j in mentions),default=0.)
            option_features.append([*is_format,len(ques.question),len(options),value==old_answer,
                                    value in score.SPECIAL,*votes,np.mean(votes),ll,worth,maximum,
                                    len(mentions),support.sum(),np.max(support,initial=0),
                                    len(arithmetic),any(a['pair'] for a in arithmetic),
                                    any('dates' in a for a in arithmetic)])
            boosts.append(np.clip(support,0.,1.))
        target=[score.correct(score.norm(v,fmt)[0],gold_answer,fmt) for v in options] if info else None
        cases.append((ids,proof,proof_labels,options,np.array(option_features,dtype='float32'),target,boosts,initial,old_answer))
        if (i+1)%200==0:
            print('Prepared',i+1,'questions',flush=True)

    folds=reader_folds(train,groups,root/'kaggle/four-output')
    folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
    out=base.copy()
    for k,(fit,held) in enumerate(folds):
        def model(x,y,leaf):
            keep=[i for i in fit if len(cases[i][x])]
            features=np.vstack([cases[i][x] for i in keep])
            labels=np.concatenate([cases[i][y] for i in keep])
            weights=np.concatenate([np.full(len(cases[i][x]),np.sqrt(gold[q.index[i]]['_w'])/
                                            np.sqrt(len(cases[i][x]))) for i in keep])
            h=HistGradientBoostingClassifier(max_iter=130,max_leaf_nodes=leaf,min_samples_leaf=55,
                       l2_regularization=7,random_state=42).fit(features,labels,sample_weight=weights/weights.mean())
            return h
        ref_model=model(1,2,13)
        answer_model=model(4,5,10)
        for i in held:
            ids,proof,_,options,rank,_,boosts,initial,old=cases[i]
            relevance=ref_model.predict_proba(proof)[:,1] if ids else np.array([])
            belief=answer_model.predict_proba(rank)[:,1]
            belief/=max(1.,belief.sum())
            incumbent=options.index(old)
            baseline=utility(belief[incumbent],initial,relevance,old)
            best=(baseline,old,initial)
            for j,(a,b,extra) in enumerate(zip(options,belief,boosts)):
                if a=='skip':
                    continue
                selected=[] if a=='no_info' else np.argsort(-(relevance+.15*extra),kind='stable')[:5].tolist()
                value=utility(b,selected,relevance,a)
                threshold=.038 if a==old else .11
                if value>best[0] and value-baseline>threshold:
                    best=(value,a,selected)
            if best[0]>baseline:
                out.loc[q.index[i]]=best[1],' '.join(str(ids[j]) for j in best[2])
        print('Completed fold',k,flush=True)
    for frame,suffix in ((train,'-oof'),(test,'')):
        out.loc[frame.index].to_csv(args.output.with_name(f'{args.output.name}{suffix}.csv'))
    compare(root/'numeric-archive-oof.csv',args.output.with_name(f'{args.output.name}-oof.csv'))


if __name__=='__main__':
    run()

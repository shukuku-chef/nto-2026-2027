"""Distinguish when an event happened from when someone wrote about it."""
import argparse
from collections import defaultdict
from datetime import date
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from sklearn.model_selection import GroupKFold

from compare import compare, read, score
from quantities import dates as date_mentions

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--output',type=Path,default=root/'calendar-reader')
args=parser.parse_args()
data=root/'data'
train,test=[read(data/f'{part}.csv') for part in ('train','test')]
questions=pd.concat([train,test])
groups=read(data/'train_groups.csv').loc[train.index,'group']
gold={r['id']:r for r in score.load_gold([str(data/'train.csv')])}
posts=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
vectors=np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
plans=json.loads((root/'checks/planned-search-lists.json').read_text())
likelihood=json.loads((root/'complete-answer-scores.json').read_text())
names=('token-pair-reranked','cloud-restricted4','cloud-restricted4-v1',
       'cloud-restricted4-v2','complete-answer-evidence','quantities','grounded-support')
readers=[pd.concat([read(root/f'{name}{s}.csv') for s in ('-oof','')]).loc[questions.index]
         for name in names]
base=readers[0]
publication=re.compile(r'\b(?:впервые|в архиве|написал\w*|сообщил\w*|появил\w* сообщен\w*)\b')
forecast=re.compile(r'\b(?:планиру\w*|обеща\w*|должн\w*|по условиям|назнач\w*|запланир\w*)\b')
completion=re.compile(r'\b(?:заработ\w*|откры\w*|заверш\w*|состоял\w*|прош[её]л\w*)\b')
iso=re.compile(r'\b20\d\d-[01]\d-[0-3]\d\b')


def words(s):
    return {w[:5] for w in re.findall(r'[а-яa-z0-9]{3,}',s.lower().replace('ё','е'))}


def build(i,r):
    question=r.question.lower()
    asks_post=bool(publication.search(question))
    asks_plan=bool(forecast.search(question))
    asked=date.fromisoformat(r.asked_at)
    answers=[t.answer.iat[i] for t in readers]
    evidence=[t.evidence.iat[i].split() for t in readers]
    values=likelihood[r.Index]
    logits=dict(zip(values['options'],values['logits']))
    plan=plans[r.Index]['rank'][:22]
    ids=list(dict.fromkeys([*(int(p) for ev in evidence for p in ev),*plan]))
    docs=posts.loc[ids]
    assert (docs.date.astype(str)<=r.asked_at).all()
    dense=vectors[len(questions)+posts.index.get_indexer(docs.index)]@vectors[i]
    query=words(question)
    clues=defaultdict(list)
    for (pid,doc),sim in zip(docs.iterrows(),dense):
        s=doc.text.lower()
        published=date.fromisoformat(str(doc.date))
        lexical=len(words(s)&query)/max(len(query),1)
        votes=sum(1/(1+ev.index(str(pid))) for ev in evidence if str(pid) in ev)
        retrieved=1/(1+plan.index(pid)) if pid in plan else 0
        refs=list(date_mentions(s,published))
        for m in iso.finditer(s):
            try: refs.append((date.fromisoformat(m[0]),m.start(),1))
            except ValueError: pass
        for day,pos,kind in refs:
            if kind in (4,5) or abs((day-published).days)>730:
                continue
            context=s[max(0,pos-85):pos+105]
            local=len(words(context)&query)/max(len(query),1)
            future=(day-asked).days
            quality=.9*float(sim)+.4*lexical+.25*local+.04*votes+.18*retrieved
            if asks_post:
                quality += .22*(kind==0)
            if asks_plan:
                quality += .14*bool(forecast.search(context))*(kind!=0)
            detail=[float(sim),lexical,votes,retrieved,local,kind==0,kind in (1,2),kind==3,
                    bool(forecast.search(context)),bool(completion.search(context)),
                    np.sign(future)*np.log1p(abs(future)),np.log1p(abs((day-published).days))]
            clues[day.isoformat()].append((quality,str(pid),detail))
    original=answers[0]
    proposed=sorted(clues,key=lambda a:max(v[0] for v in clues[a]),reverse=True)[:21]
    candidates=list(dict.fromkeys([original,*answers,'promised','no_info',*proposed]))
    options=[]
    x=[]
    y=[]
    for a in candidates:
        if a not in score.SPECIAL and not score.norm(a,'date')[1]:
            continue
        ranked=sorted(clues[a],reverse=True)
        quality,_,f=ranked[0] if ranked else (0.,'', [0.]*12)
        support=list(dict.fromkeys([p for _,p,_ in ranked]))[:3]
        citing=list(dict.fromkeys([*support,*evidence[0]]))[:5]
        if a==original or a in score.SPECIAL:
            citing=evidence[0] if a!='no_info' else []
        agreeing=[a==v for v in answers]
        x.append([a==original,*agreeing,sum(agreeing),logits.get(a,-25.),a=='promised',a=='no_info',
                  asks_post,asks_plan,quality,len(ranked),len(support),*f])
        options.append((a,' '.join(citing)))
        if r.Index in gold:
            utility=score.score_item(gold[r.Index],{'answer':a,'evidence':citing})['s']
            y.append(utility+.35)
    return np.array(x,dtype='float32'),np.array(y),options


rows={i:build(i,r) for i,r in enumerate(questions.itertuples()) if r.answer_format=='date'}
out=base.copy()
folds=[*GroupKFold(4).split(train,groups=groups),
       (np.arange(len(train)),np.arange(len(train),len(questions)))]
for fit,held in folds:
    included=[i for i in fit if i in rows]
    sizes=[len(rows[i][0]) for i in included]
    x=np.vstack([rows[i][0] for i in included])
    y=np.concatenate([rows[i][1] for i in included])
    weights=np.repeat([np.sqrt(gold[questions.index[i]]['_w']) for i in included],sizes)
    model=CatBoostRanker(loss_function='PairLogit:max_pairs=35',iterations=180,depth=3,
                         learning_rate=.055,l2_leaf_reg=12,random_seed=42,thread_count=2,
                         verbose=False,allow_writing_files=False)
    model.fit(Pool(x,label=y,group_id=np.repeat(np.arange(len(sizes)),sizes),group_weight=weights))
    for i in held:
        if i not in rows:
            continue
        x,_,options=rows[i]
        p=model.predict(x)
        best=int(p.argmax())
        if p[best]-p[0]>.25:
            out.iloc[i]=options[best]
for part,suffix in [(train,'-oof'),(test,'')]:
    result=out.loc[part.index]
    result.to_csv(args.output.with_name(f'{args.output.name}{suffix}.csv'))
    print(result.answer.ne(base.loc[part.index,'answer']).sum(),'answers changed',suffix or 'test')
compare(root/'token-pair-reranked-oof.csv',args.output.with_name(f'{args.output.name}-oof.csv'))

"""Rank explicit quantities near the requested unit and subject."""
from collections import Counter, defaultdict
from datetime import date
import json
from math import isfinite, log1p
from pathlib import Path
import re

import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from sklearn.model_selection import GroupKFold

from compare import compare, read, score
from number_words import mentions
from quantities import clean, factor, numbers, written

root=Path(__file__).resolve().parent
data=root/'data'
train,test=[read(data/f'{s}.csv') for s in ('train','test')]
questions=pd.concat([train,test])
groups=read(data/'train_groups.csv').loc[train.index,'group']
gold={r['id']:r for r in score.load_gold([str(data/'train.csv')])}
posts=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
vectors=np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
plans=json.loads((root/'checks/planned-search-lists.json').read_text())
likelihood=json.loads((root/'complete-answer-scores.json').read_text())
names=('calendar-reader','cloud-restricted4','cloud-restricted4-v1','cloud-restricted4-v2',
       'complete-answer-evidence','quantities','grounded-support','timeline')
readers=[pd.concat([read(root/f'{name}{s}.csv') for s in ('-oof','')]).loc[questions.index]
         for name in names]
base=readers[0]
arithmetic=re.compile(r'\b(?:прошло|между|на сколько|во сколько раз|сколько раз|суммарно|разница|в сумме)\b')
scale=re.compile(r'^\s*[-–]?\s*(миллиард\w*|млрд|миллион\w*|млн|тыс\w*)')
aliases=(('руб',r'руб|₽|р\.'),
         ('лет',r'лет\w*|год'),
         ('чел',r'челове\w*|люде\w*|жител\w*|гост\w*|пассажир\w*|дет\w*'),
         ('минут',r'мин(?:ут)?\w*'),
         ('метр',r'м²|метр\w*|км|\bм\b'),
         ('%',r'%|процент\w*'))


def terms(text):
    drop={'сколь','какой','какую','котор','после','перед','будет','нужно'}
    return {t[:5] for t in re.findall(r'[а-яa-z]{3,}',text.lower().replace('ё','е'))}-drop


def values(text):
    for m in numbers.finditer(text):
        x=written.get(m[0])
        if x is None:
            x=float(m[0].replace(' ','').replace(',','.'))
        yield x,m.start(),m.end(),m[0][0].isdigit()
    for x,start,stop in mentions(text):
        yield x,start,stop,False


def equal(a,b):
    return score.correct(score.norm(a,'number')[0],score.norm(b,'number')[0],'number')


def build(i,row):
    name=row.Index
    asked=date.fromisoformat(row.asked_at)
    queries=terms(row.question)
    unit=terms(row.unit)
    units=[p for k,p in aliases if k in row.unit]
    matcher=re.compile('|'.join(units)) if units else None
    expected_scale=factor(row.unit)
    answers=[r.answer.iat[i] for r in readers]
    evidence=[r.evidence.iat[i].split() for r in readers]
    planned=plans[name]['rank'][:22]
    ids=list(dict.fromkeys([*(int(p) for ev in evidence for p in ev),*planned]))
    docs=posts.loc[ids]
    assert (docs.date.astype(str)<=row.asked_at).all()
    similarities=vectors[len(questions)+posts.index.get_indexer(docs.index)]@vectors[i]
    common=Counter(t for text in docs.text for t in terms(text)&queries)
    idf={t:log1p((1+len(docs))/(1+n)) for t,n in common.items()}
    clues=defaultdict(list)
    for (pid,doc),sim in zip(docs.iterrows(),similarities):
        text=doc.text.lower().replace('\xa0',' ')
        age=(asked-date.fromisoformat(str(doc.date))).days
        rank=1/(1+planned.index(pid)) if pid in planned else 0
        vote=sum(1/(1+ls.index(str(pid))) for ls in evidence if str(pid) in ls)
        coverage=sum(idf[t] for t in (queries&terms(text)))/max(1,len(queries))
        for value,left,right,digits in values(text):
            after=text[right:right+36]
            local=terms(text[max(0,left-70):right+70])
            lexical=sum(idf.get(t,0) for t in queries&local)/max(1,len(queries))
            nearby=terms(text[max(0,left-20):right+26])
            match=len(unit&nearby)+bool(matcher and matcher.search(after[:16]))
            first=left/max(len(text),1)
            multiplier=scale.match(after)
            f=factor(multiplier[1]) if multiplier else 1.
            amount=value*f/expected_scale
            for number in dict.fromkeys((value,amount)):
                if not isfinite(number) or abs(number)>1e12:
                    continue
                quality=.6*float(sim)+.24*lexical+.08*coverage+.28*match+.02*vote+.10*rank
                features=[float(sim),lexical,coverage,match,rank,vote,log1p(age),first,
                          digits,f!=1,number==amount,1900<=number<=2100,'№' in text[max(0,left-3):left]]
                clues[clean(number)].append((quality,str(pid),features))
    tracked=likelihood[name]
    logit=dict(zip(tracked['options'],tracked['logits']))
    value_order=sorted(clues,key=lambda x:max(z[0] for z in clues[x]),reverse=True)
    candidates=list(dict.fromkeys([*answers,*value_order[:28]]))
    x,y,out=[],[],[]
    for a in candidates:
        if not score.norm(a,'number')[1]:
            continue
        ranked=sorted(clues[a],reverse=True)
        quality,_,f=ranked[0] if ranked else (0.,'', [0.]*13)
        docs=list(dict.fromkeys(pid for _,pid,_ in ranked))
        refs=list(dict.fromkeys([*docs[:2],*evidence[0]]))[:5]
        if a==answers[0] or a in score.SPECIAL:
            refs=evidence[0] if a!='no_info' else []
        agreeing=[equal(a,b) for b in answers[:-1]]
        ll=max((v for b,v in logit.items() if equal(a,b)),default=-25.)
        value=score.norm(a,'number')[0]
        value=value if isinstance(value,float) and isfinite(value) else 0
        x.append([a==answers[0],*agreeing,sum(agreeing),ll,a in score.SPECIAL,quality,len(ranked),len(docs),
                  log1p(abs(value)),value==int(value),row.level=='light',*f])
        out.append((a,' '.join(refs)))
        if name in gold:
            y.append(score.score_item(gold[name],{'answer':a,'evidence':refs})['s']+.35)
    return np.array(x,dtype='float32'),np.array(y),out


rows={i:build(i,r) for i,r in enumerate(questions.itertuples())
      if r.answer_format=='number' and not arithmetic.search(r.question.lower())}
out=base.copy()
folds=[*GroupKFold(4).split(train,groups=groups),
       (np.arange(len(train)),np.arange(len(train),len(questions)))]
for fit,held in folds:
    use=[i for i in fit if i in rows]
    count=[len(rows[i][0]) for i in use]
    feature=np.vstack([rows[i][0] for i in use])
    target=np.concatenate([rows[i][1] for i in use])
    weight=np.repeat([np.sqrt(gold[questions.index[i]]['_w']) for i in use],count)
    model=CatBoostRanker(loss_function='PairLogit:max_pairs=45',iterations=210,depth=4,
                         learning_rate=.055,l2_leaf_reg=12,random_seed=42,thread_count=2,
                         verbose=False,allow_writing_files=False)
    model.fit(Pool(feature,label=target,group_id=np.repeat(np.arange(len(use)),count),group_weight=weight))
    for i in held:
        if i not in rows:
            continue
        x,_,options=rows[i]
        p=model.predict(x)
        best=int(p.argmax())
        if p[best]-p[0]>.35:
            out.iloc[i]=options[best]
for part,suffix in [(train,'-oof'),(test,'')]:
    result=out.loc[part.index]
    result.to_csv(root/f'number-mentions{suffix}.csv')
    print(result.answer.ne(base.loc[part.index,'answer']).sum(),'answers changed',suffix or 'test')
compare(root/'calendar-reader-oof.csv',root/'number-mentions-oof.csv')

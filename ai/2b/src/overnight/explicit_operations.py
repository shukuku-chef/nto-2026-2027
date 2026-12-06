"""Verify arithmetic when a publication explicitly connects both operands."""
from collections import defaultdict
from math import log1p
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from compare import compare, read, score
from number_words import mentions
from quantities import clean, factor, numbers, written

root = Path(__file__).resolve().parent
data = root/'data'
train,test = [read(data/f'{part}.csv') for part in ('train','test')]
questions = pd.concat([train,test])
groups = read(data/'train_groups.csv').loc[train.index,'group']
gold = {r['id']:r for r in score.load_gold([str(data/'train.csv')])}
posts = pd.read_parquet(data/'corpus.parquet').set_index('post_id')
vectors = np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
plans = json.loads((root/'checks/passage-search-lists.json').read_text())


def pred(name):
    return pd.concat([read(root/f'{name}{s}.csv') for s in ('-oof','')])


base = pred('calendar-reader')
sources = [pred(name) for name in ('cloud-restricted4','cloud-restricted4-v1','cloud-restricted4-v2',
                                  'program','grounded-support','timeline','clauses')]
amount = r'(\d{1,9}(?: \d{3})*(?:[.,]\d+)?)'
mult = r'(?: *(млрд|млн|миллион\w*|миллиард\w*|тыс\w*\.?))?'
layouts = [
    re.compile(r'\bс '+amount+mult+r' (?:до|вместо) '+amount+mult),
    re.compile(r'\b(?:был\w*|составлял\w*|стоил\w*) '+amount+mult+r'.{0,52}?(?:стал\w*|теперь|выраст\w* до) '+amount+mult),
    re.compile(amount+mult+r' (?:вместо|против) '+amount+mult),
]
route = re.compile(r'на сколько|насколько|разниц|прибавк|во сколько раз|в сумме|всего.*вместе|среднесуточ|в среднем')
when = re.compile(r'\b(?:дне[йям]|суток|недел\w*|месяц\w*|лет)\b')
scale_suffix = re.compile(r'^ *(млрд|млн|миллион\w*|миллиард\w*|тыс\w*\.?)')


def tokens(text):
    return {w[:5] for w in re.findall(r'[а-яa-z0-9]{3,}',text.lower().replace('ё','е'))}


def difference(a,b):
    return score.correct(score.norm(a,'number')[0],score.norm(b,'number')[0],'number')


def operands(text,unit):
    scale=factor(unit)
    for kind,layout in enumerate(layouts):
        for m in layout.finditer(text):
            a,ma,b,mb=m.groups()
            x=float(a.replace(' ','').replace(',','.'))
            y=float(b.replace(' ','').replace(',','.'))
            if 1900<=x<=2100 and 1900<=y<=2100 and not (ma or mb):
                continue
            x*=factor(ma or mb or '')/scale
            y*=factor(mb or ma or '')/scale
            if kind==2:
                x,y=y,x
            yield x,y,m.start(),m.end(),kind


def rate_days(question):
    phrase=re.search(r'\bза\s+(.{1,35}?)\s+(?:дня|дней|суток)\b',question)
    if not phrase:
        return None
    raw=phrase[1].strip()
    if raw.isdigit():
        return int(raw)
    for v,a,b in mentions(raw):
        if a==0 and b==len(raw):
            return int(v)


def totals(text,unit,period,original):
    for m in numbers.finditer(text):
        val=written.get(m[0])
        if val is None:
            val=float(m[0].replace(' ','').replace(',','.'))
        suffix=scale_suffix.match(text[m.end():])
        amount=val*factor(suffix[1] if suffix else '')/factor(unit)
        if difference(amount,original):
            yield period,amount,m.start(),m.end(),3


def build(i,row):
    fmt=row.answer_format
    question=row.question.lower()
    if fmt!='number' or not route.search(question):
        return None
    if when.search(row.unit) and 'раз' not in row.unit:
        return None
    qid=row.Index
    original=base.at[qid,'answer']
    existing=base.at[qid,'evidence'].split()
    ev=[t.at[qid,'evidence'].split() for t in sources]
    readings=[t.at[qid,'answer'] for t in sources]
    ranked=plans[qid]['rank'][:8]
    ids=list(dict.fromkeys([*existing,*(p for ls in ev for p in ls[:2]),*map(str,ranked)]))[:20]
    q=tokens(question)
    unit=tokens(row.unit)
    is_rate='среднесуточ' in question or ('в среднем' in question and 'сутки' in question)
    period=rate_days(question) if is_rate else None
    if is_rate and (not period or period<2):
        return None
    types=['во сколько раз' in question, '%' in row.unit,
           any(t in question for t in ('в сумме','вместе')),is_rate]
    if is_rate or types[0]:
        combine=lambda a,b:abs(b/a) if a else np.nan
    elif types[1]:
        combine=lambda a,b:100*abs(b-a)/abs(a) if a else np.nan
    elif types[2]:
        combine=lambda a,b:a+b
    else:
        combine=lambda a,b:abs(b-a)
    options=defaultdict(list)
    for rank,p in enumerate(ids):
        text=posts.at[int(p),'text'].lower().replace('\xa0',' ')
        day=str(posts.at[int(p),'date'])
        assert day<=row.asked_at
        idx=posts.index.get_loc(int(p))
        similarity=float(vectors[len(questions)+idx]@vectors[i])
        values=totals(text,row.unit,period,original) if is_rate else operands(text,row.unit)
        for a,b,start,end,pattern in values:
            v=combine(a,b)
            if not np.isfinite(v) or abs(v)>1e12 or v==0:
                continue
            context=tokens(text[max(0,start-95):end+95])
            lexical=len(context&q)/max(1,len(q))
            matching=len(unit&context)
            referenced=sum(p in ls[:3] for ls in ev)
            s=similarity+.5*lexical+.08*matching+.04*referenced-.025*rank
            field=[pattern,similarity,lexical,matching,referenced,rank,
                   p in existing, any(difference(v,x) for x in readings),
                   sum(difference(v,x) for x in readings),difference(a,original),difference(b,original),
                   log1p(abs(v)),v==int(v),abs(b-a)/max(abs(a),abs(b),1)]
            options[clean(v)].append((s,p,field))
    before=score.score_item(gold[qid],{'answer':original,'evidence':existing})['s'] if qid in gold else 0
    x,y,out=[],[],[]
    for a,items in options.items():
        if difference(a,original):
            continue
        strength,p,field=max(items,key=lambda el:el[0])
        refs=list(dict.fromkeys([p,*existing]))[:5]
        x.append([row.level=='light',row.level=='heavy',*types,strength,len(items),
                  len({p for _,p,_ in items}),*field])
        out.append((a,' '.join(refs)))
        if qid in gold:
            y.append(score.score_item(gold[qid],{'answer':a,'evidence':refs})['s']-before)
    return np.array(x,dtype='float32'),np.array(y),out


def run():
    cases=[build(i,r) for i,r in enumerate(questions.itertuples())]
    out=base.copy()
    folds=[*GroupKFold(4).split(train,groups=groups),
           (np.arange(len(train)),np.arange(len(train),len(questions)))]
    for fit,held in folds:
        cases_fit=[cases[i] for i in fit if cases[i] is not None and len(cases[i][0])]
        if not cases_fit:
            continue
        x=np.vstack([u[0] for u in cases_fit])
        y=np.concatenate([u[1] for u in cases_fit])
        weight=np.concatenate([np.full(len(y),1/len(y)) for _,y,_ in cases_fit])
        scaler=StandardScaler().fit(x)
        learner=Ridge(alpha=35).fit(scaler.transform(x),y,sample_weight=weight)
        for i in held:
            if cases[i] is None or not len(cases[i][0]):
                continue
            x,_,opts=cases[i]
            margin=learner.predict(scaler.transform(x))
            best=int(margin.argmax())
            if margin[best]>.1:
                out.loc[questions.index[i]]=opts[best]
    for part,s in [(train,'-oof'),(test,'')]:
        current=out.loc[part.index]
        current.to_csv(root/f'explicit-operations{s}.csv')
        print(current.answer.ne(base.loc[part.index,'answer']).sum(),'answer changes',s or 'test')
    compare(root/'calendar-reader-oof.csv',root/'explicit-operations-oof.csv')


if __name__ == '__main__':
    run()

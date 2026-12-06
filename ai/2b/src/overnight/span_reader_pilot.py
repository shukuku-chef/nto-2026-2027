"""Fit an extractive reader on exact spans in the annotated publications."""
import argparse
from datetime import date
import json
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from compare import compare, read, score
from interval_pool import duration, events
from quantities import clean, dates, factor, numbers, written

root = Path(__file__).resolve().parent
data = root / 'data'
train, test = [read(data / f'{part}.csv') for part in ('train','test')]
questions = pd.concat([train,test])
post = pd.read_parquet(data / 'corpus.parquet').set_index('post_id')
groups = read(data / 'train_groups.csv').loc[train.index,'group']
def predictions(name):
    return pd.concat([read(root / f'{name}{s}.csv') for s in ('-oof','')])


base = predictions('calendar-reader')
readers = [predictions(name) for name in
           ('cloud-restricted4','cloud-restricted4-v1','cloud-restricted4-v2','timeline','clauses')]
linked = json.loads((root / 'linked-posts.json').read_text())
plans = json.loads((root / 'checks/planned-search-lists.json').read_text())
expressions = json.loads((root / 'program-targets-train.json').read_text())
scale = re.compile(r'^\s*[-–]?\s*(миллиард\w*|млрд|миллион\w*|млн|тыс\w*\.?)')
arithmetic = re.compile(r'\b(?:прошло|между|на сколько|насколько|во сколько раз|сколько раз|разница|в сумме|всего.*вместе)\b')


def words(text):
    return {w[:5] for w in re.findall(r'[а-яa-z0-9]{3,}',text.lower().replace('ё','е'))}


def focus(text,query):
    if len(text) <= 970:
        return text
    bounds = range(0,len(text),400)
    spans = [text[i:i+840] for i in bounds]
    return max(spans,key=lambda s:len(words(s)&query))


def context(q,p):
    d = post.loc[int(p)]
    assert str(d.date) <= q.asked_at
    text = focus(d.text,words(q.question)).replace('\xa0',' ')
    return f'Дата публикации: {d.date}. {text}',str(d.date)


def candid(qid):
    q = questions.loc[qid]
    pools = [base.at[qid,'evidence'].split(),*[r.at[qid,'evidence'].split() for r in readers]]
    out = list(dict.fromkeys([*(p for rank in range(3) for ls in pools for p in ls[rank:rank+1]),
                              *map(str,plans[qid]['rank'][:8])]))
    return [p for p in out if str(post.at[int(p),'date']) <= q.asked_at][:8]


def answers(c,publication,fmt,unit):
    if fmt == 'date':
        for day,start,kind in dates(c.lower(),date.fromisoformat(publication)):
            if kind == 0:
                loc = c.index(publication)
                yield publication, loc, loc+len(publication)
            elif kind in (1,2,3):
                close = re.match(r'[\w. /-]{1,28}',c[start:])
                if close:
                    suffix = re.split(r'\s+\S{5,}',close[0],maxsplit=1)[0].rstrip(' .')
                    yield day.isoformat(),start,start+max(len(suffix),1)
        return
    skip = c.index('. ')+2
    for m in numbers.finditer(c.lower(),skip):
        x = written.get(m[0])
        if x is None:
            x = float(m[0].replace(' ','').replace(',','.'))
        if not np.isfinite(x) or abs(x)>1e13:
            continue
        yield clean(x),m.start(),m.end()
        mult = scale.match(c[m.end():].lower())
        v = x*(factor(mult[1]) if mult else 1.)/factor(unit)
        if v != x and abs(v)<=1e13:
            yield clean(v),m.start(),m.end()+(mult.end() if mult else 0)


def equal(a,b,fmt):
    return score.correct(score.norm(a,fmt)[0],score.norm(b,fmt)[0],fmt)


def train_rows(fit):
    fit_examples = []
    rng = np.random.default_rng(591)
    for qid in train.index[fit]:
        r = train.loc[qid]
        if r.answer_format not in ('number','date'):
            continue
        listed = [p for p in r.evidence.split() if str(post.at[int(p),'date'])<=r.asked_at]
        if r.answer_format == 'date' or not arithmetic.search(r.question.lower()):
            n = 0
            for p in listed:
                text,day = context(r,p)
                spans = [(a,b) for val,a,b in answers(text,day,r.answer_format,r.unit)
                         if equal(val,r.answer,r.answer_format)]
                if spans:
                    fit_examples.append((r.question,text,*spans[0]))
                    n += 1
                if n>=2:
                    break
            if n or r.answer=='no_info':
                negative = [p for p in candid(qid) if p not in listed]
                rng.shuffle(negative)
                for p in negative[:1]:
                    text,day = context(r,p)
                    if not any(equal(a,r.answer,r.answer_format) for a,_,_ in answers(text,day,r.answer_format,r.unit)):
                        fit_examples.append((r.question,text,-1,-1))
        checked = [x for x in expressions.get(qid,[]) if x.get('report_dates')]
        if checked:
            role = events(r.question)
            example = checked[int(rng.integers(len(checked)))]
            for j,p in enumerate(example['posts']):
                query = role_prompt(r,role[j],j)
                text,day = context(r,p)
                begin = text.index(day)
                fit_examples.append((query,text,begin,begin+len(day)))
                other = example['posts'][1-j]
                if other != p:
                    negative,_ = context(r,other)
                    fit_examples.append((query,negative,-1,-1))
    return fit_examples


def role_prompt(row,fragment,side):
    label = 'начальный' if side == 0 else 'конечный'
    return f'{row.question} Назови дату публикации за {label} момент: {fragment}.'


def locate(encoded,index,start,end):
    if start<0:
        return 0,0
    offsets = encoded['offset_mapping'][index]
    where = np.array([s==1 for s in encoded.sequence_ids(index)])
    left = np.flatnonzero(where & (offsets[:,0]<=start) & (offsets[:,1]>start))
    right = np.flatnonzero(where & (offsets[:,0]<end) & (offsets[:,1]>=end))
    if len(left) and len(right):
        return int(left[0]),int(right[-1])


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fold',type=int,default=0,choices=range(5))
    parser.add_argument('--format',choices=('number','date'))
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    args = parser.parse_args()
    if args.fold < 4:
        fit,held = list(GroupKFold(4).split(train,groups=groups))[args.fold]
        assert set(groups.iloc[fit]).isdisjoint(groups.iloc[held])
    else:
        fit = np.arange(len(train))
        held = np.arange(len(train),len(questions))
    start = time.monotonic()
    torch.manual_seed(591+args.fold)
    torch.set_num_threads(2)
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.42)
    rng = np.random.default_rng(591+args.fold)
    path = root/'qa-models/tiny'
    tok = AutoTokenizer.from_pretrained(path,local_files_only=True)
    model = AutoModelForQuestionAnswering.from_pretrained(path,local_files_only=True).to(args.device)
    fit_examples = train_rows(fit)
    print('Training spans',len(fit_examples),sum(s[2]>=0 for s in fit_examples),flush=True)
    optimizer = torch.optim.AdamW(model.parameters(),lr=2.2e-5,weight_decay=.03)

    def batch(rows):
        return tok([r[0] for r in rows],[r[1] for r in rows],max_length=336,
                   truncation='only_second',padding=True,return_offsets_mapping=True,return_tensors='np')

    def model_inputs(x,idx=None):
        return {k:torch.from_numpy(v if idx is None else v[idx]).to(args.device)
                for k,v in x.items() if k != 'offset_mapping'}

    for epoch in range(3):
        model.train()
        order = rng.permutation(len(fit_examples))
        loss_total=[]
        for begin in range(0,len(order),16):
            samples = [fit_examples[i] for i in order[begin:begin+16]]
            vec = batch(samples)
            use = [(j,ix) for j,(_,_,l,r) in enumerate(samples) if (ix:=locate(vec,j,l,r)) is not None]
            if not use:
                continue
            index = [j for j,_ in use]
            l,r = zip(*(ix for _,ix in use))
            result = model(**model_inputs(vec,index),start_positions=torch.tensor(l,device=args.device),
                           end_positions=torch.tensor(r,device=args.device))
            optimizer.zero_grad(set_to_none=True)
            result.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            loss_total.append(float(result.loss.detach()))
        print('epoch',epoch+1,round(float(np.mean(loss_total)),4),
              'seconds',round(time.monotonic()-start),flush=True)

    model.eval()
    proposals = {}

    def evaluate(rows):
        values = []
        with torch.inference_mode():
            for begin in range(0,len(rows),20):
                subset = rows[begin:begin+20]
                vec = batch(subset)
                raw = model(**model_inputs(vec))
                l = raw.start_logits.cpu().numpy()
                r = raw.end_logits.cpu().numpy()
                for j,(_,_,spans) in enumerate(subset):
                    options = []
                    for val,a,b in spans:
                        if ix:=locate(vec,j,a,b):
                            x,y = ix
                            options.append((float(l[j,x]+r[j,y]-l[j,0]-r[j,0]),val))
                    values.append(max(options,default=(-np.inf,'')))
        return values

    chosen = []
    for qid in questions.index[held]:
        q = questions.loc[qid]
        if q.answer_format not in ('number','date') or args.format and q.answer_format != args.format:
            continue
        chosen.append(qid)
        if qid in linked and arithmetic.search(q.question.lower()):
            roles = events(q.question)
            ranked = []
            for j in range(2):
                ids = list(dict.fromkeys([*map(str,linked[qid][j][:6]),*candid(qid)[:3]]))
                items = []
                for p in ids:
                    text,day = context(q,p)
                    a = text.index(day)
                    items.append((role_prompt(q,roles[j],j),text,[(day,a,a+len(day))]))
                ranked.append(sorted(zip(evaluate(items),ids),reverse=True)[:4])
            options = []
            for (vl,left),p1 in ranked[0]:
                for (vr,right),p2 in ranked[1]:
                    if left and right and right>left:
                        v = duration(date.fromisoformat(left),date.fromisoformat(right),q.unit)
                        options.append((vl+vr,str(v),[p1,p2]))
            if options:
                proposals[qid] = max(options)
        elif q.answer_format == 'date' or not arithmetic.search(q.question.lower()):
            ids = candid(qid)
            items = []
            for p in ids:
                text,day = context(q,p)
                items.append((q.question,text,list(answers(text,day,q.answer_format,q.unit))))
            picks = [(*v,[p]) for v,p in zip(evaluate(items),ids) if v[1]]
            if picks:
                proposals[qid] = max(picks)
    before = base.loc[chosen]
    out = before.copy()
    for qid,(confidence,pred,refs) in proposals.items():
        if confidence < 4.0:
            continue
        evidence = list(dict.fromkeys([*refs,*before.at[qid,'evidence'].split()]))[:5]
        out.loc[qid] = [pred,' '.join(evidence)]
    checks = root/'checks'
    old = checks/f'span-reader-base-{args.fold}.csv'
    new = checks/f'span-reader-pilot-{args.fold}.csv'
    before.to_csv(old)
    out.to_csv(new)
    (checks/f'span-reader-proposals-{args.fold}.json').write_text(json.dumps(proposals))
    print('Answer changes',int(out.answer.ne(before.answer).sum()),'of',len(before),flush=True)
    if args.fold < 4:
        compare(old,new)


if __name__ == '__main__':
    run()

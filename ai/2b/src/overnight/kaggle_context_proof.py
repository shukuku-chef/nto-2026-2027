"""Measure whether a shorter source excerpt preserves the verified operands."""
from collections import Counter, defaultdict
from datetime import date
import json
from math import isclose
from pathlib import Path
import random
import re
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
source = next(inputs.rglob('factorized-input.json')).parent
root = next(inputs.rglob('specialists-input.json')).parent / 'reference/2b/overnight'
data = next(inputs.rglob('qwen-nf4')).parent / 'data'
sys.path[:0] = [str(root), str(data), str(source)]
import score
from calculation_proof import contains_number, published_date
from compact_pointer import events, operator
from focus_grounding import quantity_spans, stems
from quantities import dates as date_mentions
from split_by_ids import reader_folds

CUT = re.compile(r'(?<=[.!?])\s+|\n+')
ANCHORS = re.compile(r'\b(?:\d[\d.,:–-]*|январ\w*|феврал\w*|март\w*|апрел\w*|ма[йяе]|июн\w*|июл\w*|август\w*|'
    r'сентябр\w*|октябр\w*|ноябр\w*|декабр\w*|сегодня|вчера|завтра|дважды|половин\w*|сот\w*|тысяч\w*)\b',re.I)


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index('qid')


def load(path):
    return json.loads(path.read_text())


def original_excerpt(text, question):
    if len(text) <= 460:
        return text
    relevant = stems(question)
    lines = CUT.split(text)
    top = sorted(lines, key=lambda s: len(stems(s)&relevant)/(1+len(s)/300), reverse=True)[:3]
    return ' '.join(dict.fromkeys([lines[0][:95], *[line[:125] for line in top]])).strip()


def around(text, start, end):
    start,end = max(0,start),min(len(text),end)
    if 0 < start < len(text) and text[start-1].isalnum() and text[start].isalnum():
        match = re.search(r'\b',text[start:end])
        if match and match.start() < 18:
            start += match.start()
    if end < len(text) and text[end-1].isalnum() and text[end].isalnum():
        trim = text.rfind(' ',start,end)
        if trim > end - 18:
            end = trim
    return start,end,text[start:end].strip()


def fragments(text):
    starts = [0,*[m.end() for m in CUT.finditer(text)]]
    ends = [*[m.start() for m in CUT.finditer(text)],len(text)]
    chunks = [around(text,0,min(110,len(text)))]
    for start,end in zip(starts,ends):
        length = end-start
        if length <= 175:
            chunks.append(around(text,start,end))
        else:
            chunks.extend([around(text,start,start+168),around(text,end-168,end)])
            anchors = list(ANCHORS.finditer(text,start,end))
            for m in anchors[:14]:
                left = max(start,m.start()-83)
                right = min(end,max(m.end()+68,left+145))
                chunks.append(around(text,left,right))
    unique = dict.fromkeys(chunk for chunk in chunks if len(chunk[2]) >= 18)
    return list(unique)


def describe(row, day, clip, rank, positive_values, positive_dates):
    at, end, text = clip
    lower = text.lower().replace('ё','е').replace('\xa0',' ')
    overlap = stems(lower)
    q = stems(row.question)
    left,right = [stems(phrase) for phrase in events(row.question)]
    unit = stems(row.unit)
    dates = list(date_mentions(lower,date.fromisoformat(day)))
    dates = {d.isoformat() for d,_,kind in dates if kind in (1,2,3)} | set(re.findall(r'\b20\d\d-[01]\d-[0-3]\d\b',lower))
    numbers = [v for v,_,_ in quantity_spans(lower,row.unit)]
    cover = lambda vocabulary:len(overlap&vocabulary)/max(1,len(vocabulary))
    richness = cover(q) + .35*max(cover(left),cover(right)) + .15*cover(unit)
    literal = bool(numbers) and not operator(row.unit)
    bonus = .16 if dates and operator(row.unit) else .08 if literal else 0.
    bonus += .12*bool(unit&overlap)*literal
    fields = [cover(q),cover(left),cover(right),cover(unit),bool(dates),len(dates),len(numbers),
              any(1900<=v<=2100 for v in numbers),float(operator(row.unit) is not None),
              at==0,np.log1p(at),np.log1p(len(text)),1/(1+rank),richness+bonus]
    hit = bool(dates&positive_dates) or any(isclose(v,w,rel_tol=1e-8,abs_tol=1e-9) for v in numbers for w in positive_values)
    return fields,hit,richness+bonus


def render(record, probability=None):
    chunks, _, _, heuristic, budget, original = record
    if not chunks:
        return original
    values = heuristic if probability is None else .70*heuristic + 1.10*probability
    selected, used = [],0
    for k in np.argsort(-values,kind='stable'):
        a,b,text = chunks[k]
        if any(min(b,e)-max(a,s)>26 for s,e,_ in selected):
            continue
        space = budget-used-bool(selected)
        if len(text) > space:
            continue
        selected.append((a,b,text))
        used += len(text)+int(len(selected)>1)
        if len(selected)==3:
            break
    return ' '.join(t for _,_,t in sorted(selected)) if selected else original


def support_numeric(row, bundle, item, programs):
    annotated = {p:a for p,a in bundle.items() if p in item['_G']}
    target = item['answer']
    if row.answer_format == 'date':
        if target in score.SPECIAL:
            return False
        return published_date(target,{},annotated)
    if target in score.SPECIAL:
        return False
    if contains_number(target,row.unit,annotated):
        return True
    for program in programs:
        args,pids = program['args'],program['posts']
        if not set(pids) <= set(annotated):
            continue
        if program['op'] in ('days','months','years'):
            if all(published_date(arg,{}, {p:annotated[p]}) for arg,p in zip(args,pids)):
                return True
        elif all(contains_number(arg,row.unit,{p:annotated[p]}) for arg,p in zip(args,pids)):
            return True
    return False


def run():
    train, test = (read(data/f'{part}.csv') for part in ('train','test'))
    q = pd.concat([train,test])
    base = pd.concat([read(root/f'numeric-archive{s}.csv') for s in ('-oof','')])
    gold = {item['id']:item for item in score.load_gold([str(data/'train.csv')])}
    posts = pd.read_parquet(data/'corpus.parquet',columns=['post_id','date','text']).set_index('post_id')
    sources = [load(root/'checks'/f'{name}-search-lists.json') for name in ('planned','passage')]
    hops = load(next(inputs.rglob('two-hop-source-lists.json')))
    programs = load(root/'program-targets-train.json')
    seen = set(load(next(inputs.rglob('previous-packets.json'))))
    rng = random.Random(1651)
    strata = []
    for level,count in (('heavy',40),('medium',16)):
        ids = train.index[(train.level==level)&(train.answer_format=='number')].difference(seen).tolist()
        rng.shuffle(ids)
        strata.append(ids[:count])
    pilot = []
    for i,qid in enumerate(strata[0]):
        pilot.append(qid)
        if i%2==0 and i//2<len(strata[1]):
            pilot.append(strata[1][i//2])
    records, versions = {}, {}
    for i,row in enumerate(q.itertuples()):
        if row.answer_format not in ('number','date') or i>=len(train):
            continue
        qid = row.Index
        old = list(map(int,base.at[qid,'evidence'].split()))
        ranks = Counter()
        for bank,w in ((old,1.8),(sources[0][qid]['rank'][:12],1.),(sources[1][qid]['rank'][:12],1.1),(hops[qid]['rank'][:10],.65)):
            for k,p in enumerate(bank):
                ranks[p]+=w/(3+k)
        picked = sorted(ranks,key=ranks.get,reverse=True)[:12]
        item = gold[qid]
        proof = programs.get(qid,[])
        full,prev,current,matrix = {},{},{},{}
        for k,p in enumerate(picked):
            article = posts.loc[p]
            day,text = str(article.date),article.text
            assert day<=row.asked_at
            original = original_excerpt(text,row.question)
            full[p] = dict(id=p,date=day,text=text)
            prev[p] = dict(id=p,date=day,text=original)
            chunks = fragments(text) if len(text)>460 and len(original)>=35 else []
            values,dates = [],set()
            if p in item['_G'] and item['answer'] not in score.SPECIAL:
                if row.answer_format=='number':
                    values.append(float(item['answer']))
                else:
                    dates.add(item['answer'])
                for program in proof:
                    if program.get('report_dates'):
                        continue
                    for doc,arg in zip(program['posts'],program['args']):
                        if p!=doc:
                            continue
                        if program['op'] in ('days','months','years'):
                            dates.add(arg)
                        else:
                            values.append(float(arg))
            details = [describe(row,day,clip,k,values,dates) for clip in chunks]
            features = np.asarray([d[0] for d in details],dtype=np.float32)
            y = np.asarray([d[1] for d in details],dtype=bool)
            hand = np.asarray([d[2] for d in details],dtype=np.float32)
            matrix[p] = chunks,features,y,hand,len(original),original
            current[p] = dict(id=p,date=day,text=render(matrix[p]))
        records[i] = matrix
        versions[i] = full,prev,current
    print('Prepared context spans on',len(records),'questions',flush=True)
    groups = read(data/'train_groups.csv').loc[train.index,'group']
    learned = {}
    for fit,hold in reader_folds(train,groups,source/'kaggle/four-output'):
        examples = [doc for i in fit if i in records for doc in records[i].values() if len(doc[0])]
        x = np.vstack([doc[1] for doc in examples]); y = np.concatenate([doc[2] for doc in examples])
        model = make_pipeline(StandardScaler(), LogisticRegression(C=.25,class_weight='balanced',max_iter=450,random_state=42)).fit(x,y)
        for i in hold:
            if i not in records:
                continue
            learned[i] = {}
            for p,doc in records[i].items():
                probability = model.predict_proba(doc[1])[:,1] if len(doc[0]) else None
                text = render(doc,probability)
                assert len(text)<=doc[-2]
                learned[i][p] = dict(id=p,date=versions[i][0][p]['date'],text=text)
    buckets = defaultdict(lambda:np.zeros(6))
    pilot_rows={}
    for i,(full,base_text,hand) in versions.items():
        row=q.iloc[i]
        qid=q.index[i]
        item=gold[qid]
        if qid in pilot:
            pilot_rows[qid] = dict(qid=qid,question=row.question,date=row.asked_at,format=row.answer_format,unit=row.unit,posts=list(learned[i].values()))
        if item['answer'] in score.SPECIAL:
            continue
        labels = [support_numeric(row,docs,item,programs.get(qid,[])) for docs in (full,base_text,hand,learned[i])]
        assert all(len(learned[i][p]['text'])<=len(base_text[p]['text']) and len(hand[p]['text'])<=len(base_text[p]['text']) for p in full)
        keys = [row.answer_format, f'{row.answer_format}:{row.level}']
        if qid in pilot:
            keys.append('35b-pilot')
        for key in keys:
            buckets[key] += item['_w']*np.array([1.,*labels,labels[0] and not labels[1]])
    result = {k:dict(zip(('full','existing','focused','learned','lost_in_old_crop'),(a[1:]/a[0]).tolist())) for k,a in buckets.items()}
    print(result,flush=True)
    (out/'context-proof-metrics.json').write_text(json.dumps(result,indent=2))
    assert set(pilot)==set(pilot_rows)
    (out/'context-proof-packets.json').write_text(json.dumps([pilot_rows[qid] for qid in pilot],ensure_ascii=False))


with threadpool_limits(3):
    run()

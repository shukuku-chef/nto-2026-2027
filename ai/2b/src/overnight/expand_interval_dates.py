"""Add duration candidates that use dates written in the archive posts."""
import argparse
from collections import defaultdict
from datetime import date
import json
from math import log1p
from pathlib import Path
import re

import pandas as pd

from compact_pointer import events, operator
from compare import read, score
from focus_grounding import stems
from numeric_archive_rank import equal
from quantities import dates as date_mentions


REPORT=re.compile(r'первое сообщение|новост|объявлени|сообщен|впервые|написал|публикац')
PLAN=re.compile(r'план|обещ|должн|ожида|назнач|будет')
DONE=re.compile(r'состоял|поехал|начал|заверш|возобнов|прош[её]л|законч|заработ|откры')
ISO=re.compile(r'\b20\d\d-[01]\d-[0-3]\d\b')


def interval(a,b,unit):
    if unit=='days':
        return (b-a).days
    months=(b.year-a.year)*12+b.month-a.month-(b.day<a.day)
    return months if unit=='months' else months//12


def endpoint(role,ids,posts,asked):
    tokens=stems(role)
    report=bool(REPORT.search(role.lower()))
    planned=bool(PLAN.search(role.lower()))
    output={}
    for rank,pid in enumerate(ids):
        row=posts.loc[pid]
        published=date.fromisoformat(str(row.date))
        assert published<=asked
        text=row.text.lower()
        overlap=len(tokens&stems(text))/max(1,len(tokens))
        located=list(date_mentions(text,published))
        for m in ISO.finditer(text):
            try:
                located.append((date.fromisoformat(m[0]),m.start(),1))
            except ValueError:
                continue
        for when,pos,kind in located:
            if kind not in (0,1,2,3) or abs((when-published).days)>400 or when>asked and not planned:
                continue
            window=text[max(0,pos-85):pos+115]
            local=len(tokens&stems(window))/max(1,len(tokens))
            align=bool(PLAN.search(window)) if planned else bool(DONE.search(window))
            refers_to_post=kind==0
            quality=.64/(1+.14*rank)+.68*overlap+.55*local+.29*(report==refers_to_post)
            quality+=.22*(not refers_to_post and align)
            record=(when,pid,kind,quality)
            if quality>output.get((when,pid),(None,None,None,0.))[-1]:
                output[when,pid]=record
    return sorted(output.values(),key=lambda x:x[-1],reverse=True)[:28]


def proposals(row,links,existing,posts):
    op=operator(row.unit)
    role=events(row.question)
    if not op or role[0]==role[1] or not existing:
        return []
    asked=date.fromisoformat(row.asked_at)
    first_evidence=existing[0]['evidence'][:3]
    left,right=[endpoint(phrase,list(dict.fromkeys([*ids[:11],*first_evidence])),posts,asked)
                for phrase,ids in zip(role,links)]
    choices=defaultdict(list)
    for a,p,one,first in left:
        for b,q,two,last in right:
            if a>=b or one==two==0:
                continue
            value=str(interval(a,b,op))
            if any(equal(value,option['answer']) for option in existing):
                continue
            refs=list(dict.fromkeys([p,q,*first_evidence]))[:5]
            candidate=dict(answer=value,evidence=refs,pair=[p,q],dates=[a.isoformat(),b.isoformat()])
            choices[value].append((first+last,candidate))
    ranked=[]
    for paths in choices.values():
        strength,best=max(paths,key=lambda v:v[0])
        ranked.append((strength+.05*log1p(len(paths)),best))
    ranked.sort(key=lambda v:v[0],reverse=True)
    output=[]
    for _,candidate in ranked:
        if not any(equal(option['answer'],candidate['answer']) for option in output):
            output.append(candidate)
        if len(output)==5:
            break
    return output


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    train,test=[read(root/'data'/f'{n}.csv') for n in ('train','test')]
    q=pd.concat([train,test])
    posts=pd.read_parquet(root/'data/corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
    all_choices=json.loads(args.input.read_text())
    links=json.loads((root/'linked-posts.json').read_text())
    gold={r['id']:r for r in score.load_gold([str(root/'data/train.csv')])}
    stats=defaultdict(lambda:[0,0.,0.,0.,0.])
    for qid,choices in all_choices.items():
        row=q.loc[qid]
        additional=proposals(row,links[qid],choices,posts) if qid in links else []
        result=[*choices,*additional][:23]
        if qid in gold:
            g=gold[qid]
            w=g['_w']
            def found(options,proof=False):
                return w*any(equal(c['answer'],g['answer']) and
                           (not proof or g['answer']=='no_info' or set(c['evidence'])&set(g['_G'])) for c in options)
            bucket=stats[g['level']]
            for j,part in enumerate((1,w,found(choices),found(result),found(result,True))):
                bucket[j]+=part
        all_choices[qid]=result
    args.output.write_text(json.dumps(all_choices,ensure_ascii=False))
    for key,(n,w,before,after,proof) in stats.items():
        print(key,n,*(round(100*t/w,2) for t in (before,after,proof)),flush=True)


if __name__=='__main__':
    run()

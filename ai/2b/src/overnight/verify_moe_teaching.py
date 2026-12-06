"""Convert teacher answers into training programs only when both operands are supported."""
import argparse
from datetime import date
from decimal import Decimal, DecimalException
import importlib.util
from itertools import combinations
import json
from math import isclose
from pathlib import Path
import re
from zipfile import ZipFile

import pandas as pd
from sklearn.model_selection import GroupKFold

from calculation_proof import contains_number, formula, published_date, roles, verify_formula
from compact_pointer import events, operator
from compare import read, score
from focus_grounding import proof_score, quantity_spans, stems
from quantities import dates as date_mentions

root=Path(__file__).resolve().parent
data=root/'data'
train=read(data/'train.csv')
groups=read(data/'train_groups.csv').loc[train.index,'group']
spec=importlib.util.spec_from_file_location('formula_reader',root/'kaggle/program-four/calculate.py')
calculator=importlib.util.module_from_spec(spec)
spec.loader.exec_module(calculator)


def parse(text):
    for line in reversed(text.splitlines()):
        raw,bar,_=line.strip().strip('`*').partition('|')
        if not bar:
            continue
        expr=re.sub(r'^ответ\s*[:=]\s*','',raw.strip(),flags=re.I).strip('`* ').lower()
        match=formula.fullmatch(expr.replace('−','-'))
        if match:
            return expr,tuple(map(str.strip,match.groups()))


def program(record,row):
    result=record.get('result')
    if not result or not result[-1]:
        return None
    predicted,evidence,_=result
    expected=score.norm(train.at[row['qid'],'answer'],'number')[0]
    emitted=score.norm(predicted,'number')[0]
    if not score.correct(emitted,expected,'number'):
        return None
    cited=set(evidence.split())
    if not cited.intersection(train.at[row['qid'],'evidence'].split()):
        return None
    if not verify_formula(record['text'],row,cited):
        return None
    parsed=parse(record['text'])
    if not parsed:
        return None
    expression,(op,a,b)=parsed
    dates=[d['date'] for d in row['posts']]
    try:
        normalized,verified=calculator.compute(expression,dates)
    except (ValueError,DecimalException):
        return None
    if not verified or not score.correct(float(normalized),expected,'number'):
        return None
    supports=[]
    operands=[]
    for operand in (a,b):
        listed=[d for d in row['posts'] if str(d['id']) in cited]
        if operand.startswith('@'):
            index=int(operand[1:])-1
            doc=row['posts'][index]
            assert str(doc['id']) in cited
            carriers=[doc['id']]
            value=doc['date']
        elif op in ('days','months','years'):
            carriers=[d['id'] for d in listed if published_date(operand,row,{d['id']:d})]
            value=operand
        else:
            carriers=[d['id'] for d in listed if contains_number(operand,row['unit'],{d['id']:d})]
            value=operand
        if not carriers:
            return None
        supports.append(carriers)
        operands.append(value)
    proof=next(((p,q) for p in supports[0] for q in supports[1] if p!=q),None)
    if proof is None:
        proof=(supports[0][0],supports[1][0])
    return {'op':op,'posts':list(proof),'args':operands,
            'report_dates':a.startswith('@') and b.startswith('@')}


def literal(record,row):
    result=record.get('result')
    if not result or result[-1]:
        return None
    predicted,evidence,_=result
    target=train.loc[row['qid']]
    guess=score.norm(predicted,'number')[0]
    if not isinstance(guess,float) or not score.correct(guess,score.norm(target.answer,'number')[0],'number'):
        return None
    mentioned=set(evidence.split())&set(target.evidence.split())
    supported=[d['id'] for d in row['posts'] if str(d['id']) in mentioned
               and proof_score(predicted,row,[d])>=.55]
    if supported:
        return {'answer':target.answer,'posts':supported[:3]}


def difference_from_source(record,row):
    result=record.get('result')
    if not result or result[-1] or not re.search(roles['diff'],row['question'].lower()):
        return None
    predicted,evidence,_=result
    target=train.loc[row['qid']]
    expected=score.norm(target.answer,'number')[0]
    guess=score.norm(predicted,'number')[0]
    if not isinstance(expected,float) or not isinstance(guess,float) or not score.correct(guess,expected,'number'):
        return None
    allowed=set(evidence.split())&set(target.evidence.split())
    found={}
    for doc in row['posts']:
        if str(doc['id']) not in allowed:
            continue
        text=doc['text'].lower().replace('\xa0',' ')
        numbers=list(set(quantity_spans(text,row['unit'])))
        for (a,start,_),(b,stop,_) in combinations(numbers,2):
            if a==b or abs(start-stop)>170:
                continue
            high,low=sorted((a,b),reverse=True)
            if isclose(high-low,expected,rel_tol=1e-10,abs_tol=1e-8):
                args=(format(high,'.11g'),format(low,'.11g'))
                found.setdefault(args,doc['id'])
    if len(found)==1:
        args,pid=next(iter(found.items()))
        return {'op':'diff','posts':[pid,pid],'args':list(args),'report_dates':False}


def interval_from_sources(record,row):
    result=record.get('result')
    op=operator(row['unit'])
    if not result or result[-1] or not op:
        return None
    left,right=events(row['question'])
    if left==right:
        return None
    predicted,evidence,_=result
    target=train.loc[row['qid']]
    goal=score.norm(target.answer,'number')[0]
    guess=score.norm(predicted,'number')[0]
    if not isinstance(goal,float) or not isinstance(guess,float) or not score.correct(guess,goal,'number'):
        return None
    allowed=set(evidence.split())&set(target.evidence.split())
    asked=date.fromisoformat(row['date'])
    objects=[]
    for role in (left,right):
        tokens=stems(role)
        report=re.search(r'сообщени|новост|написал|сообщил|публикац',role.lower())
        kinds=(0,) if report else (1,2)
        witnesses=[]
        for doc in row['posts']:
            if str(doc['id']) not in allowed:
                continue
            pub=date.fromisoformat(doc['date'])
            text=doc['text'].lower()
            for value,position,kind in date_mentions(text,pub):
                if value>asked or kind not in kinds:
                    continue
                context=stems(text[max(0,position-75):position+80])
                overlap=len(tokens&context)
                if overlap:
                    witnesses.append((value,doc['id'],kind,overlap))
        objects.append(witnesses)
    found={}
    for a,p,one,first in objects[0]:
        for b,q,two,last in objects[1]:
            if a>=b:
                continue
            args=(a.isoformat(),b.isoformat())
            value,valid=calculator.compute(f'{op}({args[0]},{args[1]})',[])
            if valid and isclose(float(value),goal,rel_tol=0.,abs_tol=1e-8):
                rank=first+last
                if rank>found.get(args,(0,None))[0]:
                    found[args]=(rank,{'op':op,'posts':[p,q],'args':list(args),
                                       'report_dates':one==two==0})
    if len(found)==1:
        return next(iter(found.values()))[1]


def signature(proof):
    args=proof['args']
    if proof['op'] not in ('days','months','years'):
        args=tuple(Decimal(str(a)) for a in args)
    return proof['op'],tuple(proof['posts']),tuple(args)


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--batch',type=Path,required=True)
    parser.add_argument('--records',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--answers',type=Path,help='Also save verified values copied from a publication')
    parser.add_argument('--fold',type=int,default=0,choices=range(4))
    parser.add_argument('--student-fold',type=int,default=0,choices=range(4))
    args=parser.parse_args()
    with ZipFile(args.batch) as archive:
        rows={r['qid']:r for r in json.loads(archive.read('held.json'))}
    fit,held=list(GroupKFold(4).split(train,groups=groups))[args.fold]
    assert set(rows)<=set(train.index[fit])
    assert not set(rows)&set(train.index[held])
    archived=json.loads((root/f'kaggle/four-output/four-ids-{args.student_fold}.json').read_text())
    assert set(groups.loc[list(rows)]).isdisjoint(groups.loc[archived])
    records=[json.loads(line) for line in args.records.read_text().splitlines() if line.strip()]
    ids=[r['qid'] for r in records]
    assert ids==list(rows)[:len(records)]
    programs={}
    answers={}
    known=json.loads((root/'program-targets-train.json').read_text())
    corpus=pd.read_parquet(data/'corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
    for record in records:
        qid=record['qid']
        packet=rows[qid]
        documents=[]
        for doc in packet['posts']:
            article=corpus.loc[doc['id']]
            assert str(article.date)==doc['date']<=packet['date']
            documents.append({**doc,'text':article.text})
        row={**packet,'posts':documents}
        if row['format']!='number':
            continue
        copied=literal(record,row)
        if copied:
            answers[qid]=copied
        proof=program(record,row)
        if not proof and not copied:
            proof=interval_from_sources(record,row) or difference_from_source(record,row)
        if proof and signature(proof) not in {signature(p) for p in known.get(qid,[])}:
            programs[qid]=[proof]
    args.output.write_text(json.dumps(programs,ensure_ascii=False,indent=2))
    print(len(programs),'verified new training programs from',len(records),'teacher rows',flush=True)
    if args.answers:
        args.answers.write_text(json.dumps(answers,ensure_ascii=False,indent=2))
        print(len(answers),'verified literal answers',flush=True)


if __name__=='__main__':
    run()

"""Find arithmetic training targets supported by the annotated posts."""
from collections import Counter
from datetime import date
from decimal import Decimal
from itertools import combinations
import json
from pathlib import Path
import re

import pandas as pd

from compare import read, score
from quantities import candidates

root = Path(__file__).resolve().parent
train = read(root / 'data/train.csv')
corpus = pd.read_parquet(root / 'data/corpus.parquet').set_index('post_id')
date_units = {'дней':'days', 'месяцев':'months', 'полных месяцев':'months', 'лет':'years','год':'years'}

def duration(a,b,op):
    if op == 'days':
        return (b-a).days
    months = (b.year-a.year)*12+b.month-a.month-(b.day<a.day)
    return months if op == 'months' else months//12

def decimal(a):
    return float(Decimal(a))

def serialized(a):
    return format(Decimal(str(a)), 'f')

def match(answer,gold):
    return score.correct(float(answer),gold,'number')

def make(row,gold):
    asked=date.fromisoformat(row.asked_at)
    evidence=[int(p) for p in row.evidence.split() if str(corpus.at[int(p),'date'])<=row.asked_at]
    posts=[(corpus.at[p,'text'],date.fromisoformat(str(corpus.at[p,'date']))) for p in evidence]
    labels=[]
    op=date_units.get(row.unit)
    if op:
        for i,j in combinations(sorted(range(len(posts)),key=lambda i:posts[i][1]),2):
            a,b=posts[i][1],posts[j][1]
            if a!=b and match(duration(a,b,op),gold):
                labels.append({'op':op,'posts':[evidence[i],evidence[j]],'args':[str(a),str(b)],
                               'report_dates':True})
        if labels:
            return labels
        for i,(_,a) in enumerate(posts):
            if a<asked and match(duration(a,asked,op),gold):
                labels.append({'op':op,'posts':[evidence[i]],'args':[str(a),str(asked)],
                               'report_dates':False})
        if labels:
            return labels
    question=row.question.lower().replace('ё','е')
    operation={}
    if op:
        operation[8]=op
    if re.search(r'на сколько|насколько|разниц|больше|меньше',question):
        operation[11]='diff'
    if re.search(r'в сумме|всего|суммарн|сумма|сложить|оба',question):
        operation[12]='sum'
    if re.search(r'во сколько раз|сколько раз.*(?:больше|меньше)|отношен',question):
        operation[13]='ratio'
    if '%' in row.unit and re.search(r'прирост|вырос|увелич|рост',question):
        operation[14]='increase'
    key=serialized(gold) if gold%1 else str(int(gold))
    traces=candidates(row,posts,{key},rich=True).get(key,[])
    for kind,i,_,a,j,_,b in traces:
        if kind not in operation or not (i<len(evidence) and j<len(evidence)):
            continue
        op=operation[kind]
        if op in date_units.values():
            a,b=sorted([a,b])
            labels.append({'op':op,'posts':[evidence[i],evidence[j]],'args':[a,b],'report_dates':False})
        elif op=='sum':
            labels.append({'op':op,'posts':[evidence[i],evidence[j]],'args':[serialized(a),serialized(b)]})
        else:
            low,high=sorted([decimal(a),decimal(b)])
            args=[low,high] if op=='increase' else [high,low]
            labels.append({'op':op,'posts':[evidence[i],evidence[j]],'args':list(map(serialized,args))})
    return labels

def main():
    stats=Counter()
    targets={}
    for qid,row in train.loc[train.answer_format.eq('number')].iterrows():
        gold,valid=score.norm(row.answer,'number')
        if not valid or not isinstance(gold,float):
            continue
        labels=make(row,gold)
        if labels:
            targets[qid]=labels
            stats[row.level,labels[0]['op']]+=1
    (root/'program-targets-train.json').write_text(json.dumps(targets,ensure_ascii=False))
    print(len(targets),'train questions with checked operands')
    for key,count in sorted(stats.items()):
        print(*key,count)

if __name__=='__main__':
    main()

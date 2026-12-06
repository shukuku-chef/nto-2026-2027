"""Measure whether agreeing readers cite the same post or a date pair that supports their answer."""
from datetime import date
from itertools import combinations
import json
import re
import numpy as np
from value_features import terms, numeric

def citation_features(row, references, corpus):
    ids=list(dict.fromkeys(pid for ls in references for pid in ls[:3]))
    weights=np.array([[1/(1+ls.index(p)) if p in ls[:3] else 0 for p in ids] for ls in references])
    text=[str(corpus.at[int(p),'text']).lower().replace(',','.') for p in ids]
    dates=[date.fromisoformat(str(corpus.at[int(p),'date'])) for p in ids]
    numbers=[{numeric(s) for s in re.findall(r'(?<!\d)\d+(?:\.\d+)?',t)} for t in text]
    words=[terms(t) for t in text]
    opts=json.loads(row.options) if row.answer_format=='choice' else []
    durations=[]
    for i,j in combinations(range(len(ids)),2):
        a,b=sorted([dates[i],dates[j]])
        months=(b.year-a.year)*12+b.month-a.month-(b.day<a.day)
        val=(b-a).days if row.unit=='дней' else months if 'месяц' in row.unit else months//12
        if row.unit in ('дней','месяцев','полных месяцев','лет','год'):
            durations.append((i,j,val))
    def score(a,votes):
        trust=(weights*votes[:,None]).sum(0)
        all_votes=weights.sum(0)
        numeric_answer=numeric(a)
        hits=np.zeros(len(ids))
        if numeric_answer is not None:
            hits=np.array([any(abs(n-numeric_answer)<=.01*abs(n) for n in values) for values in numbers])
        elif row.answer_format=='choice' and a in ('a','b','c','d') and len(opts)>ord(a)-97:
            tokens=terms(opts[ord(a)-97][2:])
            hits=np.array([len(tokens & doc)/max(1,len(tokens)) for doc in words])
        elif row.answer_format=='date':
            hits=np.array([a==str(d) for d in dates])
        offsets=[min(all_votes[i],all_votes[j]) for i,j,v in durations
                 if numeric_answer is not None and abs(v-numeric_answer)<=.01*abs(v)]
        return [trust.max(initial=0),int((trust>1).sum()),float(hits@all_votes),float(hits@trust),
                (hits*trust).max(initial=0),max(offsets,default=0),sum(offsets)]
    return score

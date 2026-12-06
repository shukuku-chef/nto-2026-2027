"""Measure how well each answer agrees with the dated text and with the other readers."""
from datetime import date
import json
import re
import numpy as np

def numeric(a):
    try:return float(a.replace(',','.'))
    except ValueError:return None

def terms(s):return {w[:5] for w in re.findall(r'\w{3,}',s.lower())}

def midpoints(values):
    nums=sorted({v for a in values if (v:=numeric(a)) is not None})
    # Any central value in the overlap can match either gold according to the 1% rule.
    return [format((a+b)/2,'.9g') for a,b in zip(nums,nums[1:]) if b-a>0 and b-a<.019*min(abs(a),abs(b))]

def attributes(row,docs,proposals):
    texts=[r.text.lower().replace(',','.') for r in docs]
    dt=[date.fromisoformat(str(r.date)) for r in docs]
    qt=terms(row.question)
    parts=[[(s,terms(s)) for s in re.split(r'(?<=[.!?])\s+|\n+',t)] for t in texts]
    nums=[numeric(a) for a in proposals]
    asked=date.fromisoformat(row.asked_at)
    opts=json.loads(row.options) if row.answer_format=='choice' else []
    forms=('руб','млн','тыс','дней','человек','раз','месяц','%')
    def one(a):
        v=numeric(a)
        try: d=date.fromisoformat(a)
        except ValueError:d=None
        if opts and a in list('abcd') and len(opts)>ord(a)-97:
            val=opts[ord(a)-97][2:].lower()
        else:val=a
        words=terms(val)
        hits=[];context=[]
        rx=re.compile(r'(?<!\d)'+re.escape(val)+r'(?!\d)')
        for pp in parts:
            matches=[(rx.search(s) is not None if v is not None else len(words&ts)/max(1,len(words))) for s,ts in pp]
            hits.append(max(matches,default=0))
            context.append(max((h*len(qt&ts) for h,(_,ts) in zip(matches,pp)),default=0))
        rel=[abs(v-w)/max(.001,abs(v),abs(w)) if v is not None and w is not None else 2 for w in nums]
        return [*(s in row.unit for s in forms),len(val),len(set(proposals)),proposals.count(a),
                int(d is not None),(asked-d).days if d else 0,min((abs((t-d).days) for t in dt),default=10000) if d else 0,
                max(hits,default=0),sum(hits),hits[0] if hits else 0,max(context,default=0),
                sum(context),*rel,sum(r<=.02 for r in rel),sum(r<=.1 for r in rel),
                *(v is not None and v%k==0 for k in (1,5,10,100))]
    return one

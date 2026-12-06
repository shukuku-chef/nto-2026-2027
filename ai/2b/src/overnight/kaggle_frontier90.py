"""Measure dated, finite answer and citation pools before spending time on a selector."""
import hashlib
import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd

I=Path('/kaggle/input');W=Path('/kaggle/working')
S=next(I.rglob('specialists-input.json')).parent/'reference/2b/overnight'
D=next(I.rglob('qwen-nf4')).parent/'data'
sys.path[:0]=[str(S),str(D)]
import score
from quantities import dates
from focus_grounding import quantity_spans
from compact_pointer import operator

def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False).set_index('qid')
def load(p):return json.loads(p.read_text())
base=read(next(I.rglob('corpus-link-nested-oof.csv')))
train=read(D/'train.csv')
posts=pd.read_parquet(D/'corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
ranks=[load(S/'checks'/f'{s}-search-lists.json') for s in ('planned','passage')]
links=load(next(I.rglob('link-candidates.json')))
related=load(next(I.rglob('event-links-candidates.json')))
ext=load(S/'checks/numeric-choice-event-candidates.json')
closed={'yesno':['yes','no'],'choice':list('abcd'),'status':['done','postponed','cancelled','promised']}
def make(k,row,n):
    incumbent=base.loc[k];pids=[int(p) for p in incumbent.evidence.split()]
    # Interleave the same fixed number of documents from two retrieval methods.
    for i in range(n):
        for r in ranks:
            seq=r[k]['rank']
            if i<len(seq):pids.append(int(seq[i]))
    if n==24:pids+=list(map(int,links.get(k,[])[:12]))+list(map(int,related.get(k,[])[:12]))
    pids=list(dict.fromkeys(pids))
    assert all(str(posts.at[p,'date'])<=row.asked_at for p in pids)
    ans={incumbent.answer,'no_info','promised',*closed.get(row.answer_format,[])}
    if row.answer_format=='number':ans.update(v['answer'] for v in ext.get(k,[]))
    if row.answer_format not in ('number','date'):return ans,pids
    stamps=[]
    for p in pids:
        when=date.fromisoformat(str(posts.at[p,'date']))
        text=posts.at[p,'text'].lower().replace('ё','е')
        mentions=[d for d,pos,t in dates(text,when) if t in (1,2,3) and str(d)<=row.asked_at][:4]
        stamps.append([when,*mentions])
        if row.answer_format=='date':ans.update(map(str,stamps[-1]))
        else:
            ans.update(format(x,'.10g') for x,_,_ in list(quantity_spans(text,row.unit))[:8] if np.isfinite(x))
    if row.answer_format=='number' and operator(row.unit) in ('days','months','years'):
        # Magnitude coverage is diagnostic; chance matches are possible.
        op=operator(row.unit);end=date.fromisoformat(row.asked_at)
        unique=set(d for ds in stamps for d in ds)|{end}
        for a in unique:
            for b in unique:
                if b<a:continue
                months=(b.year-a.year)*12+b.month-a.month-(b.day<a.day)
                num=(b-a).days if op=='days' else months if op=='months' else months//12
                ans.add(str(num))
    return ans,pids

# Freeze a digest of blind candidate generation before joining training labels.
pools={};frozen=hashlib.sha256()
for k,row in train.drop(columns=['answer','evidence','level']).iterrows():
    pools[k]={}
    for size in (5,24):
        ans,pids=make(k,row,size);pools[k][size]=(ans,pids)
        frozen.update(json.dumps([k,size,sorted(ans),pids]).encode())
labels=score.load_gold([str(D/'train.csv')]);buckets=defaultdict(list)
for g in labels:
    k=g['id'];fmt=g['answer_format'];target=score.norm(g['answer'],fmt)[0]
    prior=base.loc[k]
    vals={'current':score.score_item(g,{'answer':prior.answer,'evidence':prior.evidence.split()})['s']}
    for size,(ans,ids) in pools[k].items():
        possible=any(valid and score.correct(norm,target,fmt) for norm,valid in (score.norm(a,fmt) for a in ans))
        evidence=[p for p in g['_G'] if p in set(ids)][:5]
        def val(a,e):return score.score_item(g,{'answer':a,'evidence':e})['s']
        # Skip is a legal option even when every concrete answer is wrong.
        oracle=max(-.175,val(g['answer'] if possible else prior.answer,evidence), vals['current'])
        vals.update({f'oracle_{size}':oracle,f'perfect_answer_{size}':val(g['answer'],evidence),f'possible_{size}':possible,f'num_candidates_{size}':len(ans)})
    for name in ['all',g['level'],g['level']+'/'+fmt]:
        buckets[name].append((g['_w'],vals))
report={'pool_sha256':frozen.hexdigest(),'strata':{}}
for k,rows in buckets.items():
    w=np.array([v[0] for v in rows]);r={'rows':len(rows)}
    for key in rows[0][1]:
        scale=1 if key.startswith('num_candidates') else 100
        r[key]=float(scale*np.average([v[1][key] for v in rows],weights=w))
    report['strata'][k]=r
(W/'frontier90.json').write_text(json.dumps(report,indent=2))

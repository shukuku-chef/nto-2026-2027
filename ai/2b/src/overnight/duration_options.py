"""Combine independently retrieved date pairs without adding spurious options to other questions."""
import json
import sys
import numpy as np
from compare import read
from pathlib import Path
import pandas as pd

root=Path(__file__).resolve().parent
a,b=[json.loads((root/n).read_text()) for n in ('interval-proposals.json','linked-intervals.json')]
base=pd.concat([read(root/f'three-reads-final{s}.csv') for s in ('-oof','')])

def ranked(table):
    if not table:
        return {}
    values=np.array([v[0] for v in table.values()])
    spread=max(.15,float(np.percentile(values,80)-np.percentile(values,20)))
    return {k:float(np.exp(np.clip((rec[0]-values.max())/spread,-8,0))) for k,rec in table.items()}

def build(use_reader=False):
    scores={}
    for qid,old in base.iterrows():
        if qid in a:
            first,second=ranked(a[qid]),ranked(b[qid])
            pool=list(dict.fromkeys([*first,*second]))
            vals=[np.log(.015 + .5*first.get(v,0)+.5*second.get(v,0)) for v in pool]
        else:
            pool=[old.answer] if use_reader else []
            vals=[0.] if use_reader else []
        scores[qid]=dict(options=pool,logits=vals)
    name='duration-scores.json' if use_reader else 'duration-neutral-scores.json'
    (root/name).write_text(json.dumps(scores))

def select(suffix=""):
    name="duration"+suffix
    proposed=pd.concat([read(root/f'{name}-choice{s}.csv') for s in ('-oof','')])
    result=base.copy()
    for qid in a:
        val=proposed.at[qid,'answer']
        if val==base.at[qid,'answer']:
            continue
        result.at[qid,'answer']=val
        sources=[(tbl[qid][val],list(tbl[qid]).index(val)) for tbl in (a,b) if val in tbl[qid]]
        if sources:
            pair=min(sources,key=lambda item:item[1])[0][1:]
            ids=list(map(str,pair))+result.at[qid,'evidence'].split()
            result.at[qid,'evidence']=' '.join(list(dict.fromkeys(ids))[:5])
    for part,s in [('train','-oof'),('test','')]:
        result.loc[read(root/'data'/f'{part}.csv').index].to_csv(root/f'{name}-integrated{s}.csv')

if __name__=='__main__':
    {'build': lambda:build(True), 'build-neutral':build, 'select':select, 'select-neutral':lambda:select('-neutral')}[sys.argv[1]]()

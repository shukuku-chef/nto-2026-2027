"""Reassemble the duration pointer predictions and score a grouped selector."""
import argparse
import json
from math import log1p
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from compare import compare, read, score
from compact_pointer import choose

root=Path(__file__).resolve().parent
data=root/'data'
train,test=[read(data/f'{part}.csv') for part in ('train','test')]
questions=pd.concat([train,test])
groups=read(data/'train_groups.csv').loc[train.index,'group']
gold={r['id']:r for r in score.load_gold([str(data/'train.csv')])}
posts=pd.read_parquet(data/'corpus.parquet',columns=['post_id','date']).set_index('post_id')
when=posts.date.astype(str)
def read_baseline(prefix):
    return pd.concat([read(prefix.with_name(f'{prefix.name}{s}.csv')) for s in ('-oof','')])


baseline=read_baseline(root/'calendar-reader')
links=json.loads((root/'linked-posts.json').read_text())
context=json.loads((root/'kaggle/program-input/program-context.json').read_text())


def sources(qid,old,new):
    refs=list(dict.fromkeys([*map(str,new),*old.split()]))[:5]
    assert all(when.at[int(p)]<=questions.at[qid,'asked_at'] for p in refs)
    return ' '.join(refs)


def candidates(row,qid,reference=baseline):
    q=questions.loc[qid]
    old=reference.loc[qid]
    raw=row['options']
    if not raw:
        return []
    vals=np.array([float(a) for a,_,_,_ in raw])
    weights=np.array([p for *_,p in raw])
    overlap=np.abs(vals[:,None]-vals[None,:])<=.01*np.abs(vals[None,:])
    masses=overlap@weights
    upcoming=sorted(np.arange(len(raw)),key=lambda i:(-masses[i],-weights[i],i))
    numeric=score.norm(old.answer,'number')[0]
    old_support=sum(p for x,p in zip(vals,weights) if score.correct(float(x),numeric,'number'))
    old_refs=set(old.evidence.split())
    l,r=links.get(qid,[[],[]])
    ids=row['ids'] if 'ids' in row else context[qid][:9]
    choices=[]
    used=set()
    for i in upcoming:
        a,left,right,own=raw[i]
        if a in used:
            continue
        used.add(a)
        p1,p2=ids[left],ids[right]
        refs=sources(qid,old.evidence,[p1,p2])
        delta=abs(float(a)-numeric) if isinstance(numeric,float) else abs(float(a))
        related=log1p(delta)/max(1.,log1p(abs(float(a))))
        x=[masses[i],own,masses[i]-old_support,old_support,weights.sum(),
           log1p(len(raw)),log1p(abs(float(a))),related,
           1/(1+l.index(p1)) if p1 in l else 0.,1/(1+r.index(p2)) if p2 in r else 0.,
           str(p1) in old_refs,str(p2) in old_refs,q.unit=='дней','месяц' in q.unit]
        gain=None
        if qid in gold:
            item=gold[qid]
            old_u=score.score_item(item,{'answer':old.answer,'evidence':old.evidence.split()})['s']
            new_u=score.score_item(item,{'answer':a,'evidence':refs.split()})['s']
            gain=new_u-old_u
        choices.append((a,refs,x,gain))
        if len(choices)==5:
            break
    return choices


def load(directory,k):
    base=read(directory/f'compact-pointer-{k}-base.csv') if k<4 else None
    result=read(directory/f'compact-pointer-{k}.csv')
    raw=json.loads((directory/f'compact-pointer-{k}.json').read_text())
    indexed={r['qid']:r for r in raw}
    assert len(indexed)==len(raw) and set(indexed)<=set(result.index)
    if base is not None:
        assert base.index.equals(result.index)
    return result,indexed


def calibrated(output,fit,held,table):
    x=[]
    y=[]
    weights=[]
    for qid in fit:
        choices=table[qid]
        for _,_,features,target in choices:
            assert target is not None
            x.append(features)
            y.append(target)
            weights.append(np.sqrt(gold[qid]['_w'])/len(choices))
    if not x:
        return
    scaler=StandardScaler().fit(x)
    model=Ridge(alpha=42).fit(scaler.transform(x),y,sample_weight=weights)
    for qid in held:
        choices=table[qid]
        if not choices:
            continue
        x=[c[2] for c in choices]
        expected=model.predict(scaler.transform(x))
        j=int(expected.argmax())
        if expected[j]>.12:
            output.loc[qid,['answer','evidence']]=choices[j][:2]


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--fixed-only',action='store_true')
    parser.add_argument('--base',type=Path,default=root/'calendar-reader',help='CSV stem of the starting predictions')
    args=parser.parse_args()
    sequence=range(5 if args.test else 4)
    folded=[load(args.directory,k) for k in sequence]
    seen=set()
    used_groups=set()
    reference=baseline if args.base==root/'calendar-reader' else read_baseline(args.base)
    fixed=reference.copy()
    original=reference.copy()
    tuned=reference.copy()
    table={}
    keys=[]
    for k,(frame,rows) in enumerate(folded):
        assert seen.isdisjoint(frame.index)
        seen.update(frame.index)
        if k<4:
            current_groups=set(groups.loc[frame.index])
            assert current_groups.isdisjoint(used_groups)
            used_groups.update(current_groups)
        keys.append(list(rows))
        for qid,row in rows.items():
            if not args.fixed_only:
                table[qid]=candidates(row,qid,reference)
                if row['picked']:
                    original.loc[qid]=frame.loc[qid]
            old=reference.loc[qid]
            picked=choose(row['options'],old.answer,score.norm,score.correct)
            if picked:
                answer,left,right,_=picked
                ids=row['ids'] if 'ids' in row else context[qid][:9]
                refs=sources(qid,old.evidence,[ids[left],ids[right]])
                fixed.loc[qid]=[answer,refs]
    outputs={'fixed':fixed}
    if not args.fixed_only:
        for k,chosen in enumerate(keys):
            fit=[q for i,ls in enumerate(keys[:4]) if i!=k for q in ls]
            calibrated(tuned,fit,chosen,table)
        outputs.update(original=original,calibrated=tuned)
    for name,pred in outputs.items():
        t=args.directory/f'pointer-{name}-oof.csv'
        pred.loc[train.index].to_csv(t)
        compare(args.base.with_name(f'{args.base.name}-oof.csv'),t)
        if args.test:
            pred.loc[test.index].to_csv(args.directory/f'pointer-{name}.csv')


if __name__=='__main__':
    run()

"""Use agreement on nearby numerical estimates to reduce magnitude errors."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from compare import compare, read, score
from quantities import clean

root=Path(__file__).resolve().parent
data=root/'data'
train,test=[read(data/f'{part}.csv') for part in ('train','test')]
questions=pd.concat([train,test])
groups=read(data/'train_groups.csv').loc[train.index,'group']
families=[
    ('calendar-reader','joint-proof-rank'),
    ('cloud-restricted4','cloud-restricted4-v1','cloud-restricted4-v2'),
    ('event-pair-evidence','expanded-token-evidence','duration-consensus'),
    ('grounded-support','planned-answer-choice','number-mentions'),
]
readings=[pd.concat([read(root/f'{name}{s}.csv') for s in ('-oof','')]).loc[questions.index]
          for family in families for name in family]
offsets=np.cumsum([0,*map(len,families)])
family_weight=np.array([.50,.24,.14,.12])
targets=pd.to_numeric(train.answer,errors='coerce').to_numpy()
numbers=np.column_stack([pd.to_numeric(t.answer,errors='coerce') for t in readings])
weight=np.array([r['_w'] for r in score.load_gold([str(data/'train.csv')])])
correct=np.abs(numbers[:len(train)]-targets[:,None]) <= .01*np.abs(targets[:,None])
numeric=questions.answer_format.eq('number').to_numpy()
level=questions.level.to_numpy()


def reliability(fit,i):
    general=fit[numeric[fit]]
    similar=general[level[general]==level[i]]
    p=np.average(correct[general],axis=0,weights=weight[general])
    d=np.average(correct[similar],axis=0,weights=weight[similar]) if len(similar) else p
    blended=np.maximum(.55*d+.45*p,.05)**2
    out=[]
    for k,mass in enumerate(family_weight):
        x=blended[offsets[k]:offsets[k+1]]
        out.extend(x*mass/x.sum())
    return np.array(out)


def estimate(i,fit):
    v=numbers[i,0]
    if not np.isfinite(v) or v==0:
        return None
    raw=numbers[i]
    near=np.isfinite(raw)&(np.abs(raw-v)<=.023*abs(v))
    sample=raw[near]
    if len(np.unique(sample))<2:
        return None
    weights=reliability(fit,i)[near]
    low=sample-.01*np.abs(sample)
    high=sample+.01*np.abs(sample)
    integer=np.all(sample==np.rint(sample))
    points=np.unique(np.r_[low,high,sample])
    mid=(points[1:]+points[:-1])/2
    estimates=np.r_[v,sample,mid]
    if integer:
        estimates=np.unique(np.r_[v,sample,np.floor(mid),np.ceil(mid)])
    masses=((estimates[:,None]>=low)&(estimates[:,None]<=high))@weights
    baseline=(low<=v)&(high>=v)
    pick=int(np.lexsort((np.abs(estimates-v),-masses))[0])
    if masses[pick]-weights[baseline].sum()<.085:
        return None
    best=float(estimates[pick])
    return clean(best) if best!=v else None


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    baseline=readings[0]
    out=baseline.copy()
    folds=[*GroupKFold(4).split(train,groups=groups),
           (np.arange(len(train)),np.arange(len(train),len(questions)))]
    for fit,held in folds:
        for i in held[numeric[held]]:
            result=estimate(i,fit)
            if result is not None:
                out.iat[i,0]=result
    for part,s in [(train,'-oof'),(test,'')]:
        r=out.loc[part.index]
        r.to_csv(args.output_dir/f'numeric-consensus{s}.csv')
        print(int(r.answer.ne(baseline.loc[part.index,'answer']).sum()),'answer changes',s or 'test')
    compare(root/'calendar-reader-oof.csv',args.output_dir/'numeric-consensus-oof.csv')


if __name__=='__main__':
    run()

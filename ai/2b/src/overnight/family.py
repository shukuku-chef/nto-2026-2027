"""Choose answer and evidence methods by format within a single deployable model family."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from compare import read,compare
here=Path(__file__).resolve().parent
data=here/'data'
sys.path.insert(0,str(data))
import score,submission
parser=argparse.ArgumentParser()
parser.add_argument('family',choices=['compact','2b','4b'])
args=parser.parse_args()
base=here.parent
families={
    'compact':['nli-answers','closed'],
    '2b':['option-reader','blend','ground-blend','fewshot','adapt','adapt-blend','fewshot-blend','judge','judge-stack','few-ground','trained-ground'],
    '4b':['reader4-facts','reader4-facts-calc','reader4-reason','reader4-expanded','reader4-decision']
}
def exists(path):
    return all((path.parent/(path.name+s+'.csv')).exists() for s in ('-oof',''))
def get(stem,s):
    return read(stem.parent/(stem.name+s+'.csv'))
def source_paths(names):
    return [here/n for n in names if exists(here/n)]
answers=[base/'arithmetic-dense',*source_paths(['grounded','witness',*families[args.family]])]
evidence=[base/'arithmetic-dense',*source_paths(['grounded-support'])]
if args.family=='4b':
    evidence+=source_paths(['reader4-facts','reader4-reason','expanded-support','reader4-expanded','reader4-decision'])
if args.family=='2b': evidence+=source_paths(['adapt'])
train,test=[read(data/f'{part}.csv') for part in ('train','test')]
gold=score.load_gold([str(data/'train.csv')])
groups=read(data/'train_groups.csv').loc[train.index,'group']
weights=np.array([g['_w'] for g in gold])
fmt=train.answer_format.to_numpy()
def options(stems,column,s,split):
    return [get(p,s).loc[split.index,column].values for p in stems]
ans=options(answers,'answer','-oof',train)
ev=options(evidence,'evidence','-oof',train)
# Rank evidence using AP only, independent of which answer is selected.
ap=np.array([[score.ap5(list(map(int,str(v).split())),g['_G']) if g['_G'] else 0
              for v,g in zip(e,gold)] for e in ev]).T
scores=np.array([[[score.score_item(g,{'answer':v,'evidence':str(c).split()})['s']
                   for g,v,c in zip(gold,a,e)] for a in ans] for e in ev])
def policies(fit):
    evidence_index=int(np.average(ap[fit],axis=0,weights=weights[fit]).argmax())
    values=scores[evidence_index]
    global_prior=np.average(values[:,fit],axis=1,weights=weights[fit])
    selected={}
    for f in set(fmt):
        rows=fit[fmt[fit]==f]
        local=(values[:,rows]*weights[rows]).sum(1)
        selected[f]=int((local+global_prior*12*weights[fit].mean()).argmax())
    return evidence_index,selected

def assemble(target,indices,formats,proposals,lists,policy):
    e,choice=policy
    target.iloc[indices,1]=lists[e][indices]
    for f,k in choice.items():
        subset=indices[formats[indices]==f]
        target.iloc[subset,0]=proposals[k][subset]

oof=pd.DataFrame('',index=train.index,columns=['answer','evidence'])
fold_scores=[]
for fit,held in GroupKFold(4).split(train,groups=groups):
    policy=policies(fit)
    assemble(oof,held,fmt,ans,ev,policy)
    rows=[score.score_item(gold[i],{'answer':oof.answer.iat[i],'evidence':oof.evidence.iat[i].split()}) for i in held]
    fold_scores.append(score.total(rows))
policy=policies(np.arange(len(train)))
result=pd.DataFrame('',index=test.index,columns=['answer','evidence'])
assemble(result,np.arange(len(test)),test.answer_format.values,options(answers,'answer','',test),
         options(evidence,'evidence','',test),policy)
tag='family-'+args.family
oof.to_csv(here/(tag+'-oof.csv'))
sample=read(data/'sample_submission.csv')
assert set(sample.index)==set(result.index) and result.index.is_unique
result=result.loc[sample.index]
cor=pd.read_parquet(data/'corpus.parquet',columns=['post_id','date']).set_index('post_id')
for k,r in result.iterrows():
    ids=list(map(int,r.evidence.split()))
    assert len(set(ids))==len(ids)<=5 and all(str(cor.at[j,'date'])<=test.at[k,'asked_at'] for j in ids)
    assert submission.valid_answer(r.answer,test.at[k,'answer_format'])
    if test.at[k,'answer_format']=='number' and r.answer not in score.SPECIAL:assert np.isfinite(float(r.answer))
path=here/(tag+'.csv')
result.to_csv(path)
assert not submission.validate_rows(submission.read_csv(path,['qid','answer','evidence'],exact=True),
             submission.read_csv(data/'test.csv',['qid','answer_format']),set(cor.index))
score_info=score.run(str(here/(tag+'-oof.csv')),[str(data/'train.csv')])[1]
report=dict(family=args.family,CV=score_info['S'],levels=score_info['level'],folds=fold_scores,
            evidence=evidence[policy[0]].name,answers={f:answers[k].name for f,k in policy[1].items()},
            compared=[p.name for p in answers],sha256=hashlib.sha256(path.read_bytes()).hexdigest())
(here/(tag+'.json')).write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(report,ensure_ascii=False),flush=True)
compare(here/'previous-235-oof.csv',here/(tag+'-oof.csv'))

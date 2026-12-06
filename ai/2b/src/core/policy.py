"""Choose the answer and evidence rule on held-out stories, with shrinkage."""
from pathlib import Path
import argparse
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'data'))
import score
parser=argparse.ArgumentParser()
parser.add_argument('--retrieval',default='hybrid')
args=parser.parse_args()
def read(name):
    return pd.read_csv(name,dtype=str,keep_default_na=False)
def load(part):
    q=read(root/'data'/f'{part}.csv')
    r=read(root/(args.retrieval+('-oof.csv' if part=='train' else '.csv')))
    llm=read(root/f'{args.retrieval}-qwen-{part}.csv')
    q=q.merge(r.rename(columns={'answer':'base','evidence':'base_ev'}),on='qid',validate='1:1')
    q=q.merge(llm.rename(columns={'answer':'reader','evidence':'reader_ev'}),on='qid',validate='1:1')
    return q
def options(r):
    empty={'answer':'skip','evidence':[]}
    return [dict(answer=a,evidence=e.split()) for a,e in [(r.reader,r.reader_ev),(r.reader,r.base_ev),(r.base,r.reader_ev),(r.base,r.base_ev)]]+[empty]
def key(r):
    return 'abstention' if r.reader in {'skip','no_info'} else ('agree' if r.reader==r.base else 'disagree')
tr=load('train');te=load('test')
gold={g['id']:g for g in score.load_gold([str(root/'data/train.csv')])}
values=np.array([[score.score_item(gold[r.qid],o)['s'] for o in options(r)] for r in tr.itertuples()])
weights=np.array([gold[k]['_w'] for k in tr.qid]);fmt=tr.answer_format.to_numpy();keys=np.array([key(r) for r in tr.itertuples()])
def choose(indices,rows):
    global_mean=np.average(values[indices],weights=weights[indices],axis=0)
    choices=[]
    for r in rows.itertuples():
        same=indices[fmt[indices]==r.answer_format]
        fine=same[keys[same]==key(r)]
        def shrink(group,prior,count):
            return (np.sum(values[group]*weights[group,None],axis=0)+prior*count)/(weights[group].sum()+count)
        prior=shrink(same,global_mean,20)
        expected=shrink(fine,prior,18)
        choices.append(np.argmax(expected))
    return choices
groups=tr.merge(read(root/'data/train_groups.csv'),on='qid',validate='1:1')['group']
cv=np.zeros(len(tr),dtype=int)
for it,va in GroupKFold(4).split(tr,groups=groups):
    cv[va]=choose(it,tr.iloc[va])
cv_scores=100*np.average(values,weights=weights,axis=0)
policy_score=100*np.average(values[np.arange(len(tr)),cv],weights=weights)
print('Base policy scores',cv_scores,'cross-fitted selection',policy_score,flush=True)
# Keep the simpler, fixed global rule when it wins grouped validation.
if policy_score>cv_scores.max():decisions=choose(np.arange(len(tr)),te)
else:decisions=[int(np.argmax(cv_scores))]*len(te)
rows=[]
for r,k in zip(te.itertuples(),decisions):
    o=options(r)[k]
    rows.append([r.qid,o['answer'],' '.join(o['evidence'])])
sample=read(root/'data/sample_submission.csv')
out=pd.DataFrame(rows,columns=sample.columns).set_index('qid').loc[sample.qid].reset_index()
out.to_csv(root/f'{args.retrieval}-selected.csv',index=False)

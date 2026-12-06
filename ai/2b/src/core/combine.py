"""Compare extraction and reading strategies on the same questions and held-out stories."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root/'data'))
import score

parser=argparse.ArgumentParser()
parser.add_argument('--reader-train',type=Path,required=True)
parser.add_argument('--reader-test',type=Path)
parser.add_argument('--base-dir',type=Path,default=root/'colab')
parser.add_argument('--arithmetic-dir',type=Path,default=root)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
def read(path):
    df=pd.read_csv(path,dtype=str,keep_default_na=False).set_index('qid')
    if not df.index.is_unique:raise ValueError(f'Duplicate qid in {path}')
    return df

def candidates(part,reader_file):
    q=read(root/'data'/f'{part}.csv')
    llm=read(reader_file)
    if not llm.index.isin(q.index).all():raise ValueError('Unknown reader qid')
    if part=='test' and len(llm)!=len(q):raise ValueError('Incomplete test reader')
    q=q.loc[q.index.isin(llm.index)]
    suffix='-oof.csv' if part=='train' else '.csv'
    base=read(args.base_dir/('hybrid'+suffix)).loc[q.index]
    symbolic=read(args.arithmetic_dir/('arithmetic'+suffix)).loc[q.index]
    llm=llm.loc[q.index]
    frames=[llm.copy(),symbolic.copy(),base.copy()]
    for source,evidence in [(llm,base),(symbolic,llm),(base,llm)]:
        frames.append(source.assign(evidence=evidence.evidence))
    return q,frames

q,frames=candidates('train',args.reader_train)
gold={g['id']:g for g in score.load_gold([str(root/'data/train.csv')])}
def official_values(frame):
    return np.array([score.score_item(gold[k],{'answer':r.answer,'evidence':r.evidence.split()})['s'] for k,r in frame.iterrows()])
values=np.stack([official_values(f) for f in frames],axis=1)
weights=np.array([gold[k]['_w'] for k in q.index])
fmt=q.answer_format.to_numpy()
def mean(v,w):
    return np.average(v,axis=0,weights=w)

def best_by_format(fit,targets):
    # Shrink each format to the global quality using twelve average-weight examples.
    prior=mean(values[fit],weights[fit])
    k=12*weights[fit].mean()
    mapping={}
    for name in set(targets):
        mask=fit[fmt[fit]==name]
        numerator=(weights[mask,None]*values[mask]).sum(0)+k*prior
        mapping[name]=int(numerator.argmax())
    return np.array([mapping[name] for name in targets])
groups=read(root/'data/train_groups.csv').loc[q.index,'group']
oof=np.zeros(len(q),dtype=int)
for fit,held in GroupKFold(4).split(q,groups=groups):
    oof[held]=best_by_format(fit,fmt[held])
rule_scores=100*mean(values,weights)
selected_cv=100*mean(values[np.arange(len(q)),oof],weights)
print('questions, stories',len(q),groups.nunique(),'reader/symbolic/base/reader-base/symbolic-reader/base-reader',rule_scores,'group-selected',selected_cv,flush=True)
selection='format' if selected_cv>rule_scores.max() else int(rule_scores.argmax())
def assemble(frames,which):
    result=frames[0].copy()
    for i,f in enumerate(frames):
        mask=which==i
        result.loc[mask]=f.loc[mask]
    return result
which=oof if selection=='format' else np.full(len(q),selection)
held=assemble(frames,which)
held.to_csv(args.output.with_name(args.output.stem+'-oof.csv'))
if args.reader_test:
    question,test=candidates('test',args.reader_test)
    which=best_by_format(np.arange(len(q)),question.answer_format.to_numpy()) if selection=='format' else np.full(len(question),selection)
    archive=assemble(test,which)
    archive.loc[read(root/'data/sample_submission.csv').index].to_csv(args.output)

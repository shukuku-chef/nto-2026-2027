import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='2'
os.environ['TOKENIZERS_PARALLELISM']='false'
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from transformers import AutoModel, AutoTokenizer

here=Path(__file__).resolve().parent
root=here.parents[2]
data=root/'data/8'
sys.path.insert(0,str(data/'model'))
from score import build_head, render, score_texts
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
names=pd.read_csv(data/'issues.csv').sort_values('issue_code').issue.tolist()
tok=AutoTokenizer.from_pretrained(here/'encoder',local_files_only=True)
enc=AutoModel.from_pretrained(here/'encoder',local_files_only=True).eval()
head=build_head().eval()
head.load_state_dict(torch.load(data/'model/head.pt',map_location='cpu'))
model=(tok,enc,head)
def invert(rows):
    values=np.empty((len(rows),10))
    # Iterating batches here bounds the memory used by tokenized cards.
    for i in range(0,len(rows),32):
        batch=rows.iloc[i:i+32]
        texts=[render(r,issue) for r in batch.to_dict('records') for issue in names]
        values[i:i+len(batch)]=score_texts(model,texts).reshape(-1,10)
    return values
def decode(rows,values,support):
    errors=np.abs(values-rows.score.to_numpy()[:,None])
    counts=pd.crosstab(support['product'],support.issue_code).reindex(columns=range(10),fill_value=0)
    weights=counts.reindex(rows['product']).fillna(0).to_numpy()+1
    candidates=errors<=0.0005005
    selected=np.argmax(np.where(candidates,weights,0),axis=1)
    return np.where(candidates.any(1),selected,errors.argmin(1)),candidates.sum(1)
def baseline_features(df):
    x=df.drop(columns=['id','issue_code'])
    return pd.get_dummies(x,dtype=float)
if __name__=="__main__":
    train,test=[pd.read_csv(data/f'{s}.csv') for s in ('train','test')]
    rng=np.random.default_rng(77)
    validation=np.sort(rng.choice(len(train),size=500,replace=False))
    va=train.iloc[validation].reset_index(drop=True)
    v=invert(va)
    folds={'baseline':[],'inverse':[]}
    for _,idx in StratifiedKFold(5,shuffle=True,random_state=77).split(va,va.issue_code):
        s=train.drop(index=validation[idx])
        x=baseline_features(s)
        clf=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=12,random_state=77).fit(x,s.issue_code)
        base=clf.predict(baseline_features(va.iloc[idx]).reindex(columns=x.columns,fill_value=0))
        p,_=decode(va.iloc[idx],v[idx],s)
        folds['baseline'].append(float((base==va.iloc[idx].issue_code).mean()))
        folds['inverse'].append(float((p==va.iloc[idx].issue_code).mean()))
    truth_errors=np.abs(v[np.arange(len(va)),va.issue_code]-va.score)
    print('validation',folds,'max_error',truth_errors.max(),flush=True)
    if np.median(truth_errors)>0.00055:
        raise ValueError('Scores differ from published model')
    tv=invert(test)
    p,n=decode(test,tv,train)
    sub=pd.read_csv(data/'sample_submission.csv')
    assert sub.id.equals(test.id)
    sub['issue_code']=p
    out=root/'outbox/B_8_v1'
    sub.to_csv(out.with_suffix('.csv'),index=False)
    info=dict(task=8,method='official score inversion, conditional product priors for ties',metric='accuracy',rows=len(sub),validation_rows=len(va),fold_scores=folds,cv={k:np.mean(v) for k,v in folds.items()},max_true_score_residual=float(truth_errors.max()),unique=int((n==1).sum()),ambiguous=int((n>1).sum()),unmatched=int((n==0).sum()))
    out.with_suffix('.json').write_text(json.dumps(info,indent=2))
    print(info)
    counts=pd.crosstab(train['product'],train.issue_code).reindex(columns=range(10),fill_value=0)
    config=dict(version='v1',encoder='cointegrated/rubert-tiny2',encoder_directory='encoder',head='../../../data/8/model/head.pt',rounding_tolerance=.0005005,counts={k:row.tolist() for k,row in counts.iterrows()})
    (here/'model_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))

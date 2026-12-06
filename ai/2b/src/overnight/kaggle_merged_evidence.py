from pathlib import Path
import json
import sys
import hashlib

import numpy as np
import pandas as pd

inputs = Path('/kaggle/input')
out = Path('/kaggle/working')
data = next(inputs.rglob('qwen-nf4')).parent/'data'
root = next(inputs.rglob('specialists-input.json')).parent/'reference/2b/overnight'
folds_dir = next(inputs.rglob('factorized-input.json')).parent/'kaggle/four-output'
sys.path[:0] = [str(data),str(root)]
import score
import submission
from split_by_ids import reader_folds

def read(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False).set_index('qid')

def check(frame, questions, dates):
    assert frame.index.equals(questions.index) and frame.index.is_unique
    assert list(frame.columns)==['answer','evidence']
    for key, row in frame.iterrows():
        refs=list(map(int,row.evidence.split()))
        assert len(refs)==len(set(refs))<=5 and all(str(dates.at[p])<=questions.at[key,'asked_at'] for p in refs)
        value, valid = score.norm(row.answer,questions.at[key,'answer_format'])
        assert valid and (not isinstance(value,float) or np.isfinite(value))

dates = pd.read_parquet(data/'corpus.parquet',columns=['date','post_id']).set_index('post_id').date
groups = read(data/'train_groups.csv').group
report = {}
for part, suffix in [('train','-oof'),('test','')]:
    q = read(data/f'{part}.csv')
    base = read(root/f'numeric-archive{suffix}.csv')
    choice = read(next(inputs.rglob(f'choice-search-option-search{suffix}.csv')))
    alt = read(next(inputs.rglob(f'ablation-evidence{suffix}.csv')))
    assert base.index.equals(q.index) and alt.index.equals(q.index) and choice.index.equals(q.index)
    mask=q.answer_format.eq('choice') & choice.ne(base).any(axis=1)
    merged=alt.copy()
    merged.loc[mask]=choice.loc[mask]
    check(merged,q,dates)
    path=out/f'merged-evidence{suffix}.csv'
    merged.to_csv(path)
    assert not submission.validate_rows(submission.read_csv(path,['qid','answer','evidence'],exact=True),submission.read_csv(data/f'{part}.csv',['qid','answer_format']),set(dates.index))
    report[part]={'n':len(q),'changed':int(merged.ne(base).any(axis=1).sum()),'choice_override':int(mask.sum()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    if part=='test':
        assert merged.index.equals(read(data/'sample_submission.csv').index)
        continue
    folds=reader_folds(q,groups.loc[q.index],folds_dir)
    def values(frame):
        return np.array([score.score_item(item,dict(answer=frame.at[item['id'],'answer'],evidence=frame.at[item['id'],'evidence'].split()))['s'] for item in gold])
    gold=score.load_gold([str(data/'train.csv')])
    assert [g['id'] for g in gold]==list(q.index)
    w=np.array([g['_w'] for g in gold])
    a,b=values(merged),values(base)
    totals=pd.DataFrame({'weight':w,'delta':w*(a-b)},index=q.index).groupby(groups).sum().to_numpy()
    idx=np.random.default_rng(42).integers(len(totals),size=(10000,len(totals)))
    boot=totals[idx].sum(1)
    report.update(CV=float(100*np.average(a,weights=w)),baseline=float(100*np.average(b,weights=w)),interval=(100*np.quantile(boot[:,1]/boot[:,0],[.025,.975])).tolist(),stories=len(totals),fold_deltas=[100*float(np.average((a-b)[h],weights=w[h])) for _,h in folds])
(out/'merged-metrics.json').write_text(json.dumps(report,indent=2))
print(report)

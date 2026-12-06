"""Choose the reader per answer format on other stories. Save a validated local CSV."""
from pathlib import Path
import hashlib
import json
import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from compare import read
here = Path(__file__).resolve().parent
data = here/'data'
sys.path.insert(0,str(data))
import score
import submission

def load(stem,suffix):
    return read(stem.parent/(stem.name+suffix+'.csv'))

train,test = (read(data/f'{part}.csv') for part in ('train','test'))
sample = read(data/'sample_submission.csv')
groups = read(data/'train_groups.csv').loc[train.index,'group']
gold = score.load_gold([str(data/'train.csv')])
assert [g['id'] for g in gold]==list(train.index)
weights = np.array([g['_w'] for g in gold])
stems = [here.parent/'arithmetic-dense',here/'quantities',here/'option-reader',here/'blend',
         here/'grounded',here/'ground-blend',here/'fewshot',here/'fewshot-blend',here/'adapt',here/'adapt-blend']
stems = [s for s in stems if (s.parent/(s.name+'-oof.csv')).exists() and (s.parent/(s.name+'.csv')).exists()]
training = [load(s,'-oof').loc[train.index] for s in stems]
testing = [load(s,'').loc[test.index] for s in stems]
evidence = [load(here.parent/'arithmetic-dense',s).evidence for s in ('-oof','')]
values = []
for pred in training:
    rows = [score.score_item(g,{'answer':pred.at[g['id'],'answer'],'evidence':evidence[0].at[g['id']].split()})
            for g in gold]
    values.append([r['s'] for r in rows])
values = np.array(values).T
formats = train.answer_format.to_numpy()
def select(fit):
    global_mean = np.average(values[fit],axis=0,weights=weights[fit])
    selected = {}
    for fmt in sorted(set(formats)):
        rows = fit[formats[fit]==fmt]
        prior_weight = 12*weights[fit].mean()
        total = (values[rows]*weights[rows,None]).sum(0)+prior_weight*global_mean
        selected[fmt] = int(total.argmax())
    return selected

def assemble(target,frames,ix,fmt,choices):
    for name,k in choices.items():
        subset = ix[fmt[ix]==name]
        target.iloc[subset,0] = frames[k].answer.iloc[subset].values

oof = pd.DataFrame({'answer':'','evidence':evidence[0].loc[train.index]})
folds = []
for fit,held in GroupKFold(4).split(train,groups=groups):
    choice = select(fit)
    assemble(oof,training,held,formats,choice)
    folds.append(choice)
choice = select(np.arange(len(train)))
result = pd.DataFrame({'answer':'','evidence':evidence[1].loc[test.index]})
assemble(result,testing,np.arange(len(test)),test.answer_format.values,choice)
rows = [score.score_item(g,{'answer':oof.at[g['id'],'answer'],'evidence':oof.at[g['id'],'evidence'].split()}) for g in gold]
held_score = score.total(rows)
single = 100*np.average(values,axis=0,weights=weights)
# Fix the decision to use format selection for this experiment, irrespective of its score.
result = result.loc[sample.index]
assert result.index.is_unique and list(result.columns)==list(sample.columns)
cor = pd.read_parquet(data/'corpus.parquet',columns=['post_id','date']).set_index('post_id')
for qid,row in result.iterrows():
    ids = list(map(int,row.evidence.split()))
    assert len(set(ids))==len(ids)<=5
    assert all(str(cor.at[j,'date'])<=test.at[qid,'asked_at'] for j in ids)
    assert row.answer and submission.valid_answer(row.answer,test.at[qid,'answer_format'])
    if test.at[qid,'answer_format']=='number' and row.answer not in score.SPECIAL:
        assert np.isfinite(float(row.answer))
tmp = here/'current-best.tmp.csv'
result.to_csv(tmp)
errors = submission.validate_rows(submission.read_csv(tmp,['qid','answer','evidence'],exact=True),
             submission.read_csv(data/'test.csv',['qid','answer_format']),set(cor.index))
assert not errors,errors[:1]
os.replace(tmp,here/'current-best.csv')
oof.to_csv(here/'current-best-oof.csv')
report = dict(questions=len(test),cv_questions=len(train),stories=groups.nunique(),
              candidates={s.name:float(v) for s,v in zip(stems,single)},
              selected={k:stems[v].name for k,v in choice.items()},CV=held_score,
              folds=[{k:stems[v].name for k,v in d.items()} for d in folds],
              sha256=hashlib.sha256((here/'current-best.csv').read_bytes()).hexdigest())
(here/'current-best.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(report,ensure_ascii=False),flush=True)

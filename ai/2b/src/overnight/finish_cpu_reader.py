"""Measure the fallback run separately; local and cloud CPU rows retain provenance."""
from pathlib import Path
import json
import sys
import pandas as pd
from compare import read
root=Path(__file__).resolve().parent
result=root/'kaggle/portable-cpu-output'
def load(p):
    rows=pd.DataFrame(json.loads(s) for s in p.read_text().splitlines()).set_index('qid')
    assert rows.index.is_unique
    return rows[['answer','evidence']]
train,test=[read(root/'data'/f'{s}.csv') for s in ('train','test')]
parts=[load(root/f'nf4-compact/rich-{k}.jsonl') for k in range(4)]
local=pd.concat(parts)
extra=load(result/'cpu-3.jsonl')
joined=pd.concat([local,extra.loc[~extra.index.isin(local.index)]])
assert joined.index.is_unique and set(joined.index)==set(train.index)
pred=load(result/'cpu-4.jsonl')
assert set(pred.index)==set(test.index)
joined.loc[train.index].to_csv(result/'mixed-oof.csv')
pred.loc[test.index].to_csv(result/'cpu-test.csv')
sys.path.insert(0,str(root/'data'))
import score,submission
metrics=score.run(str(result/'mixed-oof.csv'),[str(root/'data/train.csv')])[1]
dates=pd.read_parquet(root/'data/corpus.parquet',columns=['post_id','date']).set_index('post_id').date
assert not submission.validate_rows(submission.read_csv(result/'cpu-test.csv',['qid','answer','evidence'],exact=True),submission.read_csv(root/'data/test.csv',['qid','answer_format']),set(dates.index))
assert all(str(dates.at[int(v)])<=test.at[i,'asked_at'] for i,r in pred.iterrows() for v in r.evidence.split())
metrics.update(local_gpu_rows=len(local),cloud_cpu_rows=len(joined)-len(local),test_device='CPU')
(result/'mixed-metrics.json').write_text(json.dumps(metrics,indent=2))
print(metrics['S'],metrics['local_gpu_rows'],metrics['cloud_cpu_rows'])

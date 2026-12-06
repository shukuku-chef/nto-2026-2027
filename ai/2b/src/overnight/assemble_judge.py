import json
import sys
from pathlib import Path
import pandas as pd
from compare import read
here=Path(__file__).resolve().parent
name=sys.argv[1] if len(sys.argv)>1 else 'judge'
output=here/(sys.argv[2] if len(sys.argv)>2 else 'kaggle/judge-output')
train,test=[read(here/'data'/f'{s}.csv') for s in ('train','test')]
oof=pd.concat([read(output/f'judge-fold-{i}.csv') for i in range(4)])
pred=read(output/'judge-fold-4.csv')
assert oof.index.is_unique and set(oof.index)==set(train.index)
assert pred.index.is_unique and set(pred.index)==set(test.index)
oof.loc[train.index].to_csv(here/(name+'-oof.csv'))
pred.loc[test.index].to_csv(here/(name+'.csv'))
scores={}
for i in range(5):
    rows=json.loads((output/f'judge-fold-{i}.json').read_text())
    assert not scores.keys()&rows.keys()
    scores.update(rows)
assert scores.keys()==set(train.index)|set(test.index)
(here/(name+'-scores.json')).write_text(json.dumps(scores))

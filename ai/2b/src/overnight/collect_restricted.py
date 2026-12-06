from pathlib import Path
import json
import sys
import pandas as pd
from compare import read

root=Path(__file__).resolve().parent
train,test=[read(root/'data'/f'{s}.csv') for s in ('train','test')]
train_only='--train-only' in sys.argv
view=next((int(v) for v in sys.argv[1:] if v.isdigit()),0)
suffix=f'-v{view}' if view else ''
parts=[]
scores={}
for k in range(4 if train_only else 5):
    rows=pd.DataFrame(json.loads(s) for s in (root/f'nf4-compact/rich{suffix}-{k}.jsonl').read_text().splitlines()).set_index('qid')
    scores.update(rows[['confidence','margin']].to_dict('index'))
    rows=rows[['answer','evidence']]
    ids=json.loads((root/f'kaggle/four-output/four-ids-{k}.json').read_text())
    assert rows.index.is_unique and set(rows.index)==set(ids)
    if k==4:
        assert set(ids)==set(test.index)
        rows.loc[test.index].to_csv(root/f'restricted4{suffix}.csv')
    else:parts.append(rows)
oof=pd.concat(parts)
assert oof.index.is_unique and set(oof.index)==set(train.index)
confidence=root/f'restricted4{suffix}-confidence.json'
tmp=confidence.with_suffix('.tmp')
tmp.write_text(json.dumps(scores))
tmp.replace(confidence)
out=root/f'restricted4{suffix}-oof.csv'
tmp=out.with_suffix('.tmp')
oof.loc[train.index].to_csv(tmp)
tmp.replace(out)

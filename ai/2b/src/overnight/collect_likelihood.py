from pathlib import Path
import json
import numpy as np
from compare import read

root=Path(__file__).resolve().parent
result={}
for fold in range(5):
    rows=[json.loads(line) for line in (root/f'nf4-compact/likelihood-{fold}.jsonl').read_text().splitlines()]
    targets=json.loads((root/f'kaggle/four-output/four-ids-{fold}.json').read_text())
    assert len(rows)==len(targets) and {r['qid'] for r in rows}==set(targets)
    for r in rows:
        opts=r['options']
        scores=[sum(s)/len(s)**.5 for s in r['token_logp']]
        assert len(opts)==len(scores) and np.isfinite(scores).all() and r['qid'] not in result
        result[r['qid']]=dict(options=opts,logits=scores)
assert set(result)==set(read(root/'data/train.csv').index)|set(read(root/'data/test.csv').index)
(root/'complete-answer-scores.json').write_text(json.dumps(result))

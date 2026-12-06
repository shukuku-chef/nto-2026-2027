import json
from pathlib import Path
import sys
import pandas as pd
from compare import read,compare
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'data'))
import score
hints=json.loads((here/'strict-hints.json').read_text())
for part,s in [('train','-oof'),('test','')]:
    if '--test-only' in sys.argv and s:
        continue
    q=read(here/'data'/f'{part}.csv')
    base=read(here/('strict-symbolic'+s+'.csv'))
    reader=read(here/('reader4-strict'+s+'.csv'))
    result=reader.copy()
    for r in q.itertuples():
        if r.Index not in hints: continue
        a=reader.at[r.Index,'answer']
        value=score.norm(a,r.answer_format)[0]
        if not any(score.correct(value,score.norm(v,r.answer_format)[0],r.answer_format) for v in hints[r.Index][:3]):
            result.at[r.Index,'answer']=base.at[r.Index,'answer']
    result.loc[q.index].to_csv(here/('strict-end-to-end'+s+'.csv'))
if '--test-only' not in sys.argv and (here/'previous-235-oof.csv').exists():
    compare(here/'previous-235-oof.csv',here/'strict-end-to-end-oof.csv')

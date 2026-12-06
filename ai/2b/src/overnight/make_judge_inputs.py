from pathlib import Path
import json
import sys
import zipfile
import pandas as pd
from compare import read

here=Path(__file__).resolve().parent
base=here.parent
q=pd.concat([read(here/'data'/f'{s}.csv') for s in ('train','test')])
def source(name):
    return pd.concat([read(here/(name+s+'.csv')) for s in ('-oof','')]).loc[q.index]
ground=json.loads((here/'grounded-ranks.json').read_text())
other=[source(stem) for stem in ('fewshot','program','quantities','option-reader')]
ev=source('grounded-support').evidence
rows={}
for r in q.itertuples():
    if r.answer_format in ('date','number'):
        g=[a for a,_ in ground[r.Index]]
        candidates=list(dict.fromkeys(g[:5]+[f.at[r.Index,'answer'] for f in other]+g[5:]+['no_info','promised']))[:12]
    else:
        candidates={'yesno':['yes','no','promised','no_info'],
                    'status':['done','promised','postponed','cancelled','no_info'],
                    'choice':list('abcd')+['no_info','promised']}[r.answer_format]
    rows[r.Index]=dict(candidates=candidates,evidence=ev.at[r.Index])
if __name__=='__main__' and len(sys.argv)>1:
    Path(sys.argv[1]).write_text(json.dumps(rows,ensure_ascii=False))
else:
    target=here/'kaggle/judge-input'
    target.mkdir(exist_ok=True,parents=True)
    with zipfile.ZipFile(target/'candidates.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('answer-candidates.json',json.dumps(rows,ensure_ascii=False))
    (target/'dataset-metadata.json').write_text(json.dumps({'title':'NTO private answer candidates',
         'id':'shukuku/nto-private-answer-candidates','licenses':[{'name':'other'}]}))

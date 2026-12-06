"""Supply the reader with alternative answers and the operands behind arithmetic candidates."""
from pathlib import Path
import json
import sys
import pandas as pd
from compare import read

root=Path(__file__).resolve().parent
q=pd.concat([read(root/'data'/f'{s}.csv') for s in ('train','test')])
def predictions(name):
    return pd.concat([read(root/(name+s+'.csv')) for s in ('-oof','')]).loc[q.index]
ground=json.loads((root/'grounded-ranks.json').read_text())
hints=json.loads((root/'arithmetic-hints.json').read_text())
readers=[predictions(n) for n in ('adapt','fewshot','program','quantities','option-reader')]
evidence=predictions('grounded-support').evidence
rows={}
for i,r in enumerate(q.itertuples()):
    answers=[f.answer.iat[i] for f in readers]
    if r.answer_format in ('date','number'):
        g=[a for a,_ in ground[r.Index]]
        candidates=list(dict.fromkeys(answers[:2]+g[:5]+answers[2:]+g[5:]+['no_info','promised']))[:12]
    else:
        candidates={'yesno':['yes','no','promised','no_info'],'status':['done','promised','postponed','cancelled','no_info'],
                    'choice':list('abcd')+['no_info','promised']}[r.answer_format]
    docs=evidence.iat[i].split()
    other=readers[0].evidence.iat[i].split()
    merged=list(dict.fromkeys(docs[:2]+other[:2]+docs[2:]+other[2:]))[:5]
    notes=[s for s in hints.get(r.Index,[]) if '(' in s][:5]
    rows[r.Index]=dict(candidates=candidates,evidence=' '.join(merged),notes=notes)
Path(sys.argv[1]).write_text(json.dumps(rows,ensure_ascii=False))

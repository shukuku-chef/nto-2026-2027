"""Score the specialist on the archived held-out IDs and compare with the current reader."""
import argparse
import json
from pathlib import Path

import pandas as pd

from compare import compare, read

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('folder',type=Path)
parser.add_argument('--base',default='utility-choice')
args=parser.parse_args()
train,test=[read(root/'data'/f'{s}.csv') for s in ('train','test')]
context=json.loads((root/'kaggle/program-input/program-context.json').read_text())
reader=root/'kaggle/four-output'
records=[]
for fold in range(5):
    expected=[i for i in json.loads((reader/f'four-ids-{fold}.json').read_text()) if i in context]
    raw=json.loads((args.folder/f'calculation-{fold}.json').read_text())
    assert [r['qid'] for r in raw]==expected
    records.extend(raw)
pred=pd.DataFrame(records).set_index('qid')
assert pred.index.is_unique and set(pred.index)==set(context)
for name,use in [('calculation-specialist',pred.answer.ne('')),
                 ('calculation-programs',pred.answer.ne('')&pred.program&pred.evidence.ne(''))]:
    for subset,suffix in [(train,'-oof'),(test,'')]:
        out=read(root/f'{args.base}{suffix}.csv').loc[subset.index]
        idx=out.index.intersection(pred.index[use])
        for qid in idx:
            row=pred.loc[qid]
            ids=list(dict.fromkeys([*row.evidence.split(),*out.at[qid,'evidence'].split()]))[:5]
            out.loc[qid]=[row.answer,' '.join(ids) if row.answer!='no_info' else '']
        out.to_csv(root/f'{name}{suffix}.csv')
        print(name,suffix or 'test',len(idx),'specialist results',flush=True)
    compare(root/f'{args.base}-oof.csv',root/f'{name}-oof.csv')

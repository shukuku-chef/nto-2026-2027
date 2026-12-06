"""Carry an established event status forward for an identical question."""
import json
from pathlib import Path

import pandas as pd

from compare import read

root=Path(__file__).resolve().parent
counts=[0,0]
for k,(part,suffix) in enumerate((('train','-oof'),('test',''))):
    q=read(root/'data'/f'{part}.csv')
    out=read(root/f'token-pair-final{suffix}.csv')
    sources=[read(root/f'cloud-restricted4{view}{suffix}.csv') for view in ('','-v1','-v2')]
    selected=q.loc[q.answer_format.eq('status')].sort_values('asked_at')
    for _,rows in selected.groupby('question',sort=False):
        stable=None
        for row in rows.itertuples():
            qid=row.Index
            ans=out.at[qid,'answer']
            refs=out.at[qid,'evidence'].split()
            if stable and row.asked_at>stable[0] and ans in ('promised','no_info'):
                out.at[qid,'answer']='done'
                out.at[qid,'evidence']=' '.join(list(dict.fromkeys([*stable[1][:2],*refs,*stable[1][2:]]))[:5])
                counts[k]+=1
            if ans=='done' and refs and sum(t.at[qid,'answer']=='done' for t in sources)>=2:
                stable=(row.asked_at,refs)
            if ans in ('cancelled','postponed'):
                stable=None
    out.to_csv(root/f'token-status-consistent{suffix}.csv')
print('Changed train/test',counts)

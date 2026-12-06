"""Combine the specialist's grouped predictions with the archive solution."""
import argparse
import json
from pathlib import Path

import pandas as pd

from compare import compare, read


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('--folds',type=int,nargs='+',choices=range(5),default=[0,1,2,3])
    args=parser.parse_args()
    root=Path(__file__).resolve().parent
    train,test=[read(root/'data'/f'{name}.csv') for name in ('train','test')]
    q=pd.concat([train,test])
    def predictions(name):
        return pd.concat([read(root/f'{name}{s}.csv') for s in ('-oof','')])
    base=predictions('numeric-archive')
    independent=[predictions(name) for name in ('reader4-strict','reader4-reason-calc')]
    variants={name:base.copy() for name in ('evidence','joint','guarded')}
    seen=set()
    for k in args.folds:
        held=json.loads((root/f'kaggle/four-output/four-ids-{k}.json').read_text())
        active=[qid for qid in held if q.at[qid,'answer_format']=='yesno']
        assert seen.isdisjoint(active)
        seen.update(active)
        stem=args.directory/f'yesno-pointer-{k}'
        copies=[read(stem.with_name(f'{stem.name}-{name}.csv')) for name in ('base','evidence','joint')]
        assert all(list(frame.index)==active for frame in copies)
        previous, cited, proposed=copies
        assert base.loc[active].equals(previous)
        variants['evidence'].loc[active]=cited
        variants['joint'].loc[active]=proposed
        guarded=cited.copy()
        for qid in active:
            answer=proposed.at[qid,'answer']
            if answer!=previous.at[qid,'answer'] and any(p.at[qid,'answer']==answer for p in independent):
                guarded.loc[qid]=proposed.loc[qid]
        variants['guarded'].loc[active]=guarded
    for name,pred in variants.items():
        path=args.directory/f'yesno-{name}-oof.csv'
        pred.loc[train.index].to_csv(path)
        print(name,flush=True)
        compare(root/'numeric-archive-oof.csv',path)
        if 4 in args.folds:
            pred.loc[test.index].to_csv(args.directory/f'yesno-{name}.csv')


if __name__=='__main__':
    run()

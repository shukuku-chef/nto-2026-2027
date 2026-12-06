"""Collect the 200 held predictions from the supervised teacher pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import pandas as pd
from sklearn.model_selection import GroupKFold

from compare import compare, read, score

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('download_dir',type=Path)
parser.add_argument('--after',type=float,required=True)
args=parser.parse_args()
data=root/'data'
sys.path.insert(0,str(data))
from submission import valid_answer
train=read(data/'train.csv')
groups=read(data/'train_groups.csv').loc[train.index,'group']
_,held=next(GroupKFold(4).split(train,groups=groups))
expected=train.index[held]
posts=pd.read_parquet(data/'corpus.parquet',columns=['post_id','date']).set_index('post_id').date.astype(str)

while True:
    for source in sorted(args.download_dir.glob('nto2b-trained-proof*.csv')):
        try:
            if source.stat().st_mtime<args.after:
                continue
            frame=read(source)
        except (OSError,ValueError,AssertionError):
            continue
        if not frame.index.equals(expected) or list(frame.columns)!=['answer','evidence']:
            continue
        for qid,row in frame.iterrows():
            assert valid_answer(row.answer,train.at[qid,'answer_format'])
            ids=list(map(int,row.evidence.split()))
            assert len(ids)==len(set(ids))<=5
            assert all(posts.at[p]<=train.at[qid,'asked_at'] for p in ids)
        target=root/'checks/colab-trained-proof-0.csv'
        shutil.copyfile(source,target)
        baseline=root/'token-pair-reranked-oof.csv'
        compare(baseline,target)
        metric=score.run(str(target),[str(data/'train.csv')],subset=True)[1]
        meta={'method':'Qwen 9B QLoRA ranking teacher','rows':len(frame),'seed':3107,
              'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'metrics':metric}
        (root/'checks/colab-trained-proof-0-metrics.json').write_text(json.dumps(meta,indent=2))
        print('Score',metric['S'],flush=True)
        raise SystemExit(0)
    time.sleep(40)

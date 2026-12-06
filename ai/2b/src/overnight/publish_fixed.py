"""Record a fixed out-of-fold pipeline and validate the corresponding test CSV."""
import argparse
from datetime import datetime
from best_result import save_best
import hashlib
import json
from pathlib import Path
import shutil
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from compare import read,compare

here=Path(__file__).resolve().parent
data=here/'data'
sys.path.insert(0,str(data))
import score,submission
parser=argparse.ArgumentParser()
parser.add_argument('stage')
parser.add_argument('family')
parser.add_argument('--supersedes',help='Replace an invalidated release even if its reported CV was higher')
args=parser.parse_args()
stage,family=args.stage,args.family
p=here/(stage+'.csv')
o=here/(stage+'-oof.csv')
train,test=[read(data/f'{s}.csv') for s in ('train','test')]
oof,frame=read(o),read(p)
assert set(oof.index)==set(train.index) and frame.index.equals(read(data/'sample_submission.csv').index)
assert list(frame.columns)==['answer','evidence']
dates=pd.read_parquet(data/'corpus.parquet',columns=['post_id','date']).set_index('post_id').date
assert not submission.validate_rows(submission.read_csv(p,['qid','answer','evidence'],exact=True),
             submission.read_csv(data/'test.csv',['qid','answer_format']),set(dates.index))
for qid,row in frame.iterrows():
    ids=list(map(int,row.evidence.split()))
    assert len(set(ids))==len(ids)<=5 and all(str(dates.at[j])<=test.at[qid,'asked_at'] for j in ids)
    if test.at[qid,'answer_format']=='number' and row.answer not in score.SPECIAL:assert np.isfinite(float(row.answer))
rows,res=score.run(str(o),[str(data/'train.csv')])
groups=read(data/'train_groups.csv').loc[train.index,'group']
folds=[score.total([rows[i] for i in v]) for _,v in GroupKFold(4).split(train,groups=groups)]
report=dict(stage=stage,family=family,CV=res['S'],levels=res['level'],folds=folds,
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),type='fixed pipeline')
(here/(stage+'-metrics.json')).write_text(json.dumps(report,indent=2)+'\n')
save_best(report, p, o, supersedes=args.supersedes)
print(report,flush=True)
compare(here/'previous-235-oof.csv',o)
with (here.parent.parent/'EXPERIMENTS.md').open('a') as f:
    f.write(f"\n{datetime.now():%d.%m %H:%M}, 2Б. {stage}, фиксированный вариант, S {res['S']:.4f} "
            f"на 800 OOF-вопросах. Уровни: {res['level']}. Проверены 400 строк, "
            "порядок qid, формат ответов и даты доказательств. LB не измерялся.\n")

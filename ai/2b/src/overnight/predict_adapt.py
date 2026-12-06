"""Rebuild the E5 index and answer any official-format question file with the trained 2B reader."""
import argparse
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import pandas as pd

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('questions',type=Path)
parser.add_argument('output',type=Path)
parser.add_argument('--data',type=Path,default=root/'data')
parser.add_argument('--e5',type=Path,default=root.parent/'e5-fp16')
parser.add_argument('--qwen',type=Path,default=root.parent/'qwen-nf4')
parser.add_argument('--adapter',type=Path,default=(root/'models/dense-adapter-4' if (root/'models').is_dir() else root/'kaggle/output/dense-adapter-4'))
parser.add_argument('--retriever',type=Path,default=(root/'models/retriever' if (root/'models').is_dir() else root.parent.parent/'cloud-kaggle/2b'))
args=parser.parse_args()
for name in vars(args):setattr(args,name,getattr(args,name).resolve())
args.output.parent.mkdir(exist_ok=True,parents=True)
q=pd.read_csv(args.questions,dtype=str,keep_default_na=False)
q=q[['qid','question','asked_at','answer_format','unit','options']].copy()
if not q.qid.is_unique or q.qid.eq('').any():raise ValueError('qid must be unique and nonempty')
original=q.qid.tolist()
train_ids=pd.read_csv(args.data/'train.csv',usecols=['qid'],dtype=str).qid
prefix='predict-'
while train_ids.str.startswith(prefix).any():prefix+='q-'
q.qid=[prefix+str(k) for k in range(len(q))]
dates=pd.read_parquet(args.data/'corpus.parquet',columns=['date'])
active=q[pd.to_datetime(q.asked_at)>=pd.Timestamp(dates.date.min())]
out=q[['qid']].assign(answer='no_info',evidence='').set_index('qid')
env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
with tempfile.TemporaryDirectory(prefix='.nto-adapt-',dir=args.output.parent) as tmp:
    work=Path(tmp)
    data=work/'data'
    data.mkdir()
    for f in ['train.csv','train_groups.csv','corpus.parquet','score.py','submission.py']:
        (data/f).symlink_to(args.data/f)
    active.to_csv(data/'test.csv',index=False)
    active[['qid']].assign(answer='skip',evidence='').to_csv(data/'sample_submission.csv',index=False)
    def run(script,*args):
        subprocess.run([sys.executable,'-u',str(script),*map(str,args)],cwd=work,env=env,check=True)
    if len(active):
        for name,path in [('e5-fp16',args.e5),('qwen-nf4',args.qwen),('dense-adapter-4',args.adapter)]:
            (work/name).symlink_to(path)
        if not (args.adapter/'adapter_model.safetensors').is_file():raise FileNotFoundError(args.adapter)
        for script in ('hybrid','gpu_index','adapt'):
            shutil.copyfile(root.parent/(script+'.py'),work/(script+'.py'))
        run(work/'gpu_index.py')
        run(work/'hybrid.py')
        run(root/'dense_inference.py',work,args.retriever)
        # adapt.py reads a training frame for indexing. At inference it only iterates over test.
        (work/'dense-oof.csv').symlink_to(work/'hybrid-oof.csv')
        run(work/'adapt.py','--retrieval','dense','--fold','4')
        predicted=pd.read_csv(work/'dense-adapt-4.csv',dtype=str,keep_default_na=False).set_index('qid')
        assert predicted.index.equals(pd.Index(active.qid))
        out.loc[predicted.index]=predicted
    out.index=pd.Index(original,name='qid')
    path=work/'answers.csv'
    out.to_csv(path)
    run(data/'submission.py',path,'--questions',args.questions,'--corpus',args.data/'corpus.parquet')
    path.replace(args.output)

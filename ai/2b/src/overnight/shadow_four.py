"""Recompute the 4B reader and answer selector with every reserved story held out."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
import numpy as np
import pandas as pd
from compare import read,compare

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--socket',required=True)
args=parser.parse_args()
work=root/'isolated-fold'
work.mkdir(exist_ok=True)
with zipfile.ZipFile(root/'kaggle/shadow-output/isolated-readers.zip') as archive:
    assert all(n.startswith('reference/') and '..' not in Path(n).parts for n in archive.namelist())
    archive.extractall(work)
base=work/'reference/2b'
stage=base/'overnight'
data=base/'data'
for n in ('corpus.parquet','score.py','submission.py'):
    dest=data/n
    if not dest.exists():dest.symlink_to((root/'data'/n).resolve())
if not (stage/'data').exists():(stage/'data').symlink_to(data)
for name in ['reader4','local_gguf','compare','four_stack','support','value_features']:
    shutil.copyfile(root/(name+'.py'),stage/(name+'.py'))
orig=read(root/'data/train.csv')
train,test=[read(data/f'{s}.csv') for s in ('train','test')]
groups=read(root/'data/train_groups.csv')
assert set(train.index).isdisjoint(test.index) and set(orig.index)==set(train.index)|set(test.index)
assert set(groups.loc[train.index,'group']).isdisjoint(groups.loc[test.index,'group'])
new=pd.concat([train,test]).index
old=np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
corpus_rows=len(old)-len(orig)-len(read(root/'data/test.csv'))
v=np.lib.format.open_memmap(base/'e5-vectors.npy','w+',shape=(len(new)+corpus_rows,old.shape[1]),dtype='f')
v[:len(new)]=old[orig.index.get_indexer(new)]
v[len(new):]=old[-corpus_rows:]
del v
def run(script,*args):
    subprocess.run([sys.executable,'-u',str(stage/(script+'.py')),*args],cwd=stage,check=True)
run('reader4','--mode','facts','--socket',args.socket)
run('four_stack','--pairwise','pair','reader4-facts','reader4-facts-calc')
run('support','pair','reserved','--reader-evidence','reader4-facts')
out=root/'isolated-four.csv'
shutil.copyfile(stage/'reserved.csv',out)
subprocess.run([sys.executable,str(data/'submission.py'),str(out),'--questions',str(data/'test.csv'),
                '--corpus',str(data/'corpus.parquet')],check=True)
sys.path.insert(0,str(data))
import score
metrics=score.run(str(out),[str(root/'data/train.csv')],subset=True)[1]
joint=read(root/'paired-facts-support-oof.csv').loc[test.index]
joint.to_csv(work/'development-same.csv')
metrics['development_same_groups']=score.run(str(work/'development-same.csv'),[str(root/'data/train.csv')],subset=True)[1]['S']
(root/'isolated-four.json').write_text(json.dumps(metrics,indent=2)+'\n')
print(metrics,flush=True)
compare(work/'development-same.csv',out)

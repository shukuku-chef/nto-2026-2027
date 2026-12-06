"""Evaluate two, three and four verified one-T4 branches as they finish training."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

p=argparse.ArgumentParser()
p.add_argument('training',type=Path)
p.add_argument('views',type=Path)
p.add_argument('work',type=Path)
a=p.parse_args()
work=a.work.resolve()
training=a.training.resolve()
work.mkdir(exist_ok=True)
for name in ['blend_bert.py','decode.py','backbone_frozen.py','semantic.py','meta.py','sibling.py',
             'edits.py','relation.py','proper_blend.py','post_crf.py']:
    shutil.copy2(training/name,work/name)
env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','PYTHONHASHSEED':'42'}
limit=time.monotonic()+5*3600
def link(name,source):
    while not source.exists():
        if time.monotonic()>limit:raise TimeoutError(str(source))
        time.sleep(10)
    target=work/name
    if not target.exists():target.symlink_to(source)
def from_training(*names):
    for name in names:link(name,training/name)
def run(*args):
    print('Running',*args,flush=True)
    subprocess.run([sys.executable,'-u',*args],cwd=work,env=env,check=True)
from_training('data','relation-scores.npz','modern-nli.npy','bert-cf-probs.npz','compact-cf-modern-probs.npz')
link('modern-tta-probs.npz',a.views.resolve()/'modern-tta-probs.npz')
start=time.monotonic()
run('blend_bert.py','--encoder','modern-tta','--output','modern-tta-mix')
run('decode.py','--model','modern-tta-mix')
run('backbone_frozen.py','modern-tta','--nli','modern-nli.npy')
timing={'view_postprocessing':round(time.monotonic()-start,2)}
encoders=['bert-cf','modern-tta']
calibrated=['compact-cf-modern','modern-tta-mix-meta-frozen']
for count in (2,3,4):
    if count==3:encoders.append('align');calibrated.append('compact-align-modern')
    if count==4:encoders.append('consistent');calibrated.append('consistent-mix-meta-frozen')
    if count>2:from_training(encoders[-1]+'-probs.npz',calibrated[-1]+'-probs.npz')
    before=time.monotonic()
    name='strict-views-'+str(count)
    run('proper_blend.py',*calibrated,'--output',name+'-fit')
    run('post_crf.py','--baseline',name+'-fit','--encoders',*encoders,'--output',name)
    timing[name]=round(time.monotonic()-before,2)
    (work/'timings.json').write_text(json.dumps(timing,indent=2))

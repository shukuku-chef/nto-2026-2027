"""Rebuild duration retrieval without touching the 200 held-out answers."""
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

from compare import compare, read, score

root=Path(__file__).resolve().parent
job=root/'kaggle/restricted-holdout-output'
data=root/'isolated-fold/reference/2b'
stage=data/'overnight'
fit,held=[read(data/'data'/f'{name}.csv') for name in ('train','test')]
assert len(fit)==600 and len(held)==200 and 'answer' not in held.columns
all_groups=read(root/'data/train_groups.csv')
assert set(all_groups.loc[fit.index,'group']).isdisjoint(all_groups.loc[held.index,'group'])

def link(dst, src):
    if dst.exists():
        assert dst.resolve()==src.resolve()
    else:
        dst.symlink_to(src.resolve())

def make_index():
    target=data/'retrieval-candidates.npz'
    if target.exists():
        return
    q=pd.concat([fit,held])
    day=pd.read_parquet(data/'data/corpus.parquet',columns=['date']).date.to_numpy(dtype='datetime64[D]')
    emb=np.load(data/'e5-vectors.npy',mmap_mode='r')
    assert len(emb)==len(q)+len(day)
    ids=np.full((len(q),45),-1,dtype='int32')
    for start in range(0,len(q),16):
        batch=emb[len(q):]@emb[start:min(len(q),start+16)].T
        for j,s in enumerate(batch.T,start):
            allowed=np.flatnonzero(day<=np.datetime64(q.asked_at.iat[j],'D'))
            k=min(45,len(allowed))
            if k:
                selected=allowed[np.argpartition(-s[allowed],k-1)[:k]]
                ids[j,:k]=selected[np.argsort(-s[selected],kind='stable')]
    np.savez(target,idx=ids)

def prepare():
    names=['interval_pairs','interval_pool','linked_intervals','reader_choices','vocabulary','locate_events',
           'endpoint_tokens','program_targets','endpoint_roles','choose_interval','merge_duration_answers']
    for name in names:
        shutil.copyfile(root/f'{name}.py',stage/f'{name}.py')
    for name in ('weights','e5-fp16'):
        link(data/name,root.parent/name)
    link(stage/'nf4-compact',root/'nf4-compact')
    source=stage/'kaggle/portable-output'
    source.mkdir(parents=True,exist_ok=True)
    (stage/'checks').mkdir(exist_ok=True)
    for suffix in ('-oof',''):
        for view in ('','-v1','-v2'):
            name=f'restricted4{view}{suffix}.csv'
            link(stage/f'cloud-{name}',stage/name)
            link(source/name,stage/name)
        link(stage/f'three-reads-final{suffix}.csv',stage/f'restricted-views-2-ranked{suffix}.csv')

def run(*args):
    print(*args,flush=True)
    subprocess.run([sys.executable,*args],cwd=stage,check=True)

def main():
    make_index()
    prepare()
    run('interval_pairs.py')
    run('interval_pool.py')
    run('linked_intervals.py')
    run('program_targets.py')
    run('locate_events.py')
    run('endpoint_tokens.py')
    run('endpoint_roles.py')
    run('choose_interval.py','--locations','checks/event-token-roles.jsonl','--pair-evidence','--output','independent-durations')
    run('merge_duration_answers.py','--base','three-source-metric','--reader','independent-durations',
        '--output','independent-duration-final','--use-current-duration-answers')
    prediction=stage/'independent-duration-final.csv'
    out=read(prediction)
    assert out.index.equals(held.index) and len(out)==200
    dates=pd.read_parquet(data/'data/corpus.parquet',columns=['date','post_id']).set_index('post_id').date.astype(str)
    assert all(dates.at[int(pid)]<=held.at[qid,'asked_at'] for qid, ev in out.evidence.items() for pid in ev.split())
    shutil.copyfile(prediction,job/'reserved-independent-duration-final.csv')
    compare(stage/'three-source-metric.csv',prediction)
    result=score.run(str(prediction),[str(root/'data/train.csv')],subset=True)[1]
    import json
    (job/'reserved-independent-duration-metrics.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':
    main()

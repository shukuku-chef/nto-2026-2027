"""Compare repeated one-T4 predictions as soon as the second baseline finishes."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

stage=Path(__file__).resolve().parents[1]
first=stage/'strict-run-1'
second=stage/'strict-run-2'
name='compact-modern-dual'
elapsed={}
for label,run in [('first',first),('second',second)]:
    time_log=json.loads((run/'timings.json').read_text())
    steps=time_log['steps'][:13]
    if len(steps)!=13 or any(s['returncode'] for s in steps):
        raise RuntimeError('The baseline still has unfinished steps')
    elapsed[label]=sum(s['seconds'] for s in steps)
expected=['contradicted','not_stated','supported']
train=pd.read_csv(stage/'data/train.csv')
y=pd.Categorical(train.label,categories=expected).codes
report={'seconds_for_first_13_steps':elapsed}
with np.load(first/f'{name}-probs.npz') as a,np.load(second/f'{name}-probs.npz') as b:
    for key,n in [('train',len(y)),('test',len(pd.read_csv(stage/'data/test.csv')))]:
        x,z=a[key],b[key]
        assert x.shape==z.shape==(n,3) and np.isfinite(x).all() and np.isfinite(z).all()
        report[key]={'same_bytes':x.dtype==z.dtype and x.tobytes()==z.tobytes(),
                     'max_absolute_difference':float(np.abs(x-z).max()),
                     'different_labels':int(np.sum(x.argmax(1)!=z.argmax(1)))}
        if key=='train':report['second_oof_macro_f1']=100*f1_score(y,z.argmax(1),average='macro')
digests=[hashlib.sha256((run/f'{name}.csv').read_bytes()).hexdigest() for run in (first,second)]
report['csv_hashes']=digests
report['csv_identical']=digests[0]==digests[1]
(second/'baseline-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))

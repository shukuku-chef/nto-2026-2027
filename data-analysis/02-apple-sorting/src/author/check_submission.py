"""Check the on-disk CSV before using the Datanto upload form."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from solve import inputs

def validate(task,path):
    if path.suffix!='.csv' or path.stat().st_size>20_000_000:
        raise ValueError('Expected CSV within the size limit')
    _,te,s=inputs(task)
    p=pd.read_csv(path)
    if not p.columns.equals(s.columns) or not p.id.equals(s.id):
        raise ValueError('Columns, row order, count or ID dtype differ from the sample')
    if not p.id.is_unique or set(p.id)!=set(te.id):
        raise ValueError('Duplicate or missing test ID')
    v=p.iloc[:,1]
    if not pd.api.types.is_numeric_dtype(v) or not np.isfinite(v).all():
        raise ValueError('Non-numeric or non-finite prediction')
    if task==10 and not pd.api.types.is_integer_dtype(v):
        raise ValueError('Topic must be an integer')
    if not v.between(0,5 if task==10 else 1).all():
        raise ValueError('Prediction outside the expected range')
    print(f'{len(p)} rows, {v.dtype}, SHA256 {hashlib.sha256(path.read_bytes()).hexdigest()}')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('task',type=int,choices=(2,10));parser.add_argument('csv',type=Path)
    args=parser.parse_args()
    validate(args.task,args.csv)

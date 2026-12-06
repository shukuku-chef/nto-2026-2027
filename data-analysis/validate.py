from pathlib import Path
import sys
import numpy as np
import pandas as pd
task, path = sys.argv[1:]
directory = Path(__file__).parent / 'data' / task
sample = pd.read_csv(directory / 'sample_submission.csv')
df = pd.read_csv(path)
assert list(df.columns) == list(sample.columns) and len(df) == len(sample)
ids, pred = df.columns
assert df[ids].is_unique and sample[ids].is_unique and (df[ids].dtype == sample[ids].dtype)
assert df[ids].equals(sample[ids]) and df.notna().all().all()
assert pd.api.types.is_numeric_dtype(df[pred]) and np.isfinite(df[pred]).all()
classes = {'3':3,'6':10,'8':10,'10':6}
if task in classes:
    assert pd.api.types.is_integer_dtype(df[pred]) and df[pred].between(0,classes[task]-1).all()
if task in ('1','4','7'):
    assert (df[pred]>=0).all()
print(task, len(df), list(df.columns))

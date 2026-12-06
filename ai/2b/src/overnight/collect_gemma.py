from pathlib import Path
import pandas as pd
from compare import read
root=Path(__file__).resolve().parent
rows=pd.concat([read(root/f'kaggle/gemma-{s}-output/gemma-{k}.csv') for k,s in enumerate(['even','odd'])])
assert rows.index.is_unique
train,test=[read(root/f'data/{s}.csv') for s in ('train','test')]
assert set(rows.index)==set(train.index)|set(test.index)
for part,s in [(train,'-oof'),(test,'')]:rows.loc[part.index].to_csv(root/f'gemma{s}.csv')

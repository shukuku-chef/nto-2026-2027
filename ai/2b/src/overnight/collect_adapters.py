from pathlib import Path
import pandas as pd
from compare import read
here=Path(__file__).resolve().parent
train,test=[read(here/'data'/f'{s}.csv') for s in ('train','test')]
oof=pd.concat([read(here/f'adapt4-{i}.csv') for i in range(4)])
pred=read(here/'adapt4-4.csv')
assert oof.index.is_unique and set(oof.index)==set(train.index)
assert pred.index.is_unique and set(pred.index)==set(test.index)
oof.loc[train.index].to_csv(here/'adapt4-oof.csv')
pred.loc[test.index].to_csv(here/'adapt4.csv')

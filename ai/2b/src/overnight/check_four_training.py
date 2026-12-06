from pathlib import Path
import json
import sys
import shutil
import pandas as pd
from compare import read,score,compare
root=Path(__file__).resolve().parent
folder=root/(sys.argv[1] if len(sys.argv)>1 else 'kaggle/four-output')
train=read(root/'data/train.csv')
test=read(root/'data/test.csv')
groups=read(root/'data/train_groups.csv')
parts=[]
for k in range(5):
    rows=read(folder/f'four-nf4-{k}.csv')
    ids=json.loads((folder/f'four-ids-{k}.json').read_text())
    assert rows.index.is_unique and list(rows.index)==ids
    if k==4:
        assert set(ids)==set(test.index)
    else:
        assert not set(groups.loc[ids,'group'])&set(groups.loc[train.index.difference(ids),'group'])
        parts.append(rows)
oof=pd.concat(parts)
assert oof.index.is_unique and set(oof.index)==set(train.index)
p=folder/'four-training-oof.csv'
oof.loc[train.index].to_csv(p)
if len(sys.argv)>2:
    name=sys.argv[2]
    shutil.copyfile(p,root/(name+'-oof.csv'))
    read(folder/'four-nf4-4.csv').loc[test.index].to_csv(root/(name+'.csv'))
r=score.run(str(p),[str(root/'data/train.csv')])[1]
(folder/'training-report.json').write_text(json.dumps(r,indent=2)+'\n')
print('training precision',r['S'],r['level'])
compare(root/'reader4-reason-oof.csv',p)

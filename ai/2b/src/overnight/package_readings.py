"""Store the training features needed to combine independent archive readings."""
from pathlib import Path
import json
import sys
import zipfile
import pandas as pd

root=Path(__file__).resolve().parent
last=int(sys.argv[1])
assert last in (1,2)
train=pd.read_csv(root/'data/train.csv').qid.tolist()
dest=root/'deploy'
archive=dest/'2b-archive-nf4.zip'
out=dest/f'2b-readings-{last}.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for v in range(1,last+1):
        name=f'restricted4-v{v}'
        p=root/(name+'-oof.csv')
        q=pd.read_csv(p,dtype=str)
        assert q.qid.is_unique and set(q.qid)==set(train)
        z.write(p,'training/reference/2b/overnight/'+p.name)
        scores=json.loads((root/(name+'-confidence.json')).read_text())
        z.writestr('training-confidence/'+name+'.json',json.dumps({i:scores[i] for i in train}))
with zipfile.ZipFile(archive) as base,zipfile.ZipFile(out) as delta:
    assert not set(base.namelist())&set(delta.namelist()) and delta.testzip() is None
    size=archive.stat().st_size+out.stat().st_size
    assert size<2_000_000_000,size
print(out.name,'combined archive upper bound',size)

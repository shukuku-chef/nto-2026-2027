"""Pack only the unlabeled questions and dated posts used by the teacher pilot."""
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from compare import read

root=Path(__file__).resolve().parent
data=root/'data'
plan=json.loads((root/'kaggle/reasoning-input/reasoning-input.json').read_text())
train=read(data/'train.csv')
qids=[r['qid'] for r in plan]
assert len(set(qids))==len(qids) and set(qids)<=set(train.index)
columns=['question','asked_at','answer_format','unit','options']
questions=train.loc[qids,columns]
posts=pd.read_parquet(data/'corpus.parquet',columns=['post_id','date','text']).set_index('post_id')
keep=sorted({int(p) for r in plan for p in r['posts']})
for r in plan:
    assert all(str(posts.at[int(p),'date'])<=questions.at[r['qid'],'asked_at'] for p in r['posts'])
buffer=io.BytesIO()
posts.loc[keep].reset_index().to_parquet(buffer,index=False)
path=root/'colab-teacher-input.zip'
with ZipFile(path,'w',ZIP_DEFLATED) as z:
    z.write(root/'kaggle/reasoning/reason.py','reason.py')
    z.write(data/'submission.py','submission.py')
    z.writestr('reasoning-input.json',json.dumps(plan,ensure_ascii=False))
    z.writestr('train.csv',questions.to_csv())
    z.writestr('test.csv',questions.iloc[:0].to_csv())
    z.writestr('corpus.parquet',buffer.getvalue())
with ZipFile(path) as z:
    assert z.testzip() is None
with path.open('rb') as f:
    print(path, path.stat().st_size, hashlib.file_digest(f,'sha256').hexdigest())

"""Prepare a fixed, stratified 32-question pilot without answer labels."""
import hashlib
import json
from pathlib import Path
import random
import re
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from compare import read

root=Path(__file__).resolve().parent
data=root/'data'
train=read(data/'train.csv')
post=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
passages=json.loads((root/'checks/passage-search-lists.json').read_text())
plans=json.loads((root/'checks/planned-search-lists.json').read_text())
base=read(root/'calendar-reader-oof.csv')
with ZipFile('/tmp/nto2b-colab-calculation.zip') as archive:
    rows=json.loads(archive.read('held.json'))
rng=random.Random(1469)
selected=[]
for level,n in [('heavy',14),('medium',10),('light',8)]:
    candidates=[r for r in rows if train.at[r['qid'],'level']==level]
    selected.extend(rng.sample(candidates,n))
rng.shuffle(selected)


def terms(text):
    return {w[:5] for w in re.findall(r'[а-яa-z0-9]{3,}',text.lower().replace('ё','е'))}


def excerpt(text,query):
    if len(text)<=350:
        return text
    parts=re.split(r'(?<=[.!?])\s+|\n+',text)
    key=terms(query)
    ranked=sorted(parts,key=lambda p:len(terms(p)&key)/(1+len(p)/350),reverse=True)
    return ' '.join(dict.fromkeys([parts[0][:95],ranked[0][:165],ranked[1][:95] if len(ranked)>1 else ''])).strip()


for row in selected:
    q=row['qid']
    raw=[x['id'] for x in row['posts']]
    ids=list(dict.fromkeys([*raw,*passages[q]['rank'][:4],*plans[q]['rank'][:4]]))[:14]
    row['posts']=[]
    for pid in ids:
        p=post.loc[pid]
        assert str(p.date)<=row['date']
        row['posts'].append({'id':pid,'date':str(p.date),'text':excerpt(p.text,row['question'])})
assert len({r['qid'] for r in selected})==32
assert all(set(r)=={'qid','question','date','format','unit','posts'} for r in selected)
out=Path('/tmp/nto2b-colab-moe.zip')
with ZipFile(out,'w',ZIP_DEFLATED) as z:
    z.write(root/'colab_moe_pilot.py','pilot.py')
    z.write(root/'kaggle/program-four/calculate.py','calculate.py')
    z.write(data/'submission.py','submission.py')
    z.writestr('held.json',json.dumps(selected,ensure_ascii=False))
out.chmod(0o600)
base.loc[[r['qid'] for r in selected]].to_csv(root/'checks/colab-moe-base.csv')
with out.open('rb') as f:
    print(len(selected),'unlabeled validation rows',hashlib.file_digest(f,'sha256').hexdigest())

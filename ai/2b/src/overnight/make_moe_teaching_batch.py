"""Prepare training-only questions for verified arithmetic demonstrations."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from compare import read, score
from interval_pool import events

root=Path(__file__).resolve().parent
data=root/'data'
train=read(data/'train.csv')
groups=read(data/'train_groups.csv').loc[train.index,'group']
posts=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
baseline=read(root/'best-local-oof.csv')
plans=json.loads((root/'checks/planned-search-lists.json').read_text())
linked=json.loads((root/'linked-posts.json').read_text())
programs=json.loads((root/'program-targets-train.json').read_text())
gold={r['id']:r for r in score.load_gold([str(data/'train.csv')])}


def clipping(text,question,width):
    if len(text)<=width:
        return text
    tokens=lambda s:{w[:5] for w in re.findall(r'\w{3,}',s.lower())}
    pieces=re.split(r'(?<=[.!?])\s+|\n+',text)
    target=tokens(question)
    best=max(pieces,key=lambda s:len(target&tokens(s))/(1+len(s)/330))
    return best[:width] if best==pieces[0] else pieces[0][:70]+' '+best[:width-71]


def status(qid):
    row=train.loc[qid]
    original=baseline.loc[qid]
    target=score.score_item(gold[qid],{'answer':original.answer,'evidence':original.evidence.split()})
    kind='duration' if qid in linked else 'number'
    return kind,target['a']>0,qid in programs


def pack(qid,rng):
    row=train.loc[qid]
    annotated=gold[qid]['_G']
    existing=list(map(int,baseline.at[qid,'evidence'].split()))
    pair_docs=[p for side in linked.get(qid,[[],[]]) for p in side[:3]]
    main=list(dict.fromkeys([*annotated[:4],*existing[:4],*pair_docs,*plans[qid]['rank'][:8]]))
    main=[p for p in main if str(posts.at[p,'date'])<=row.asked_at][:9]
    rng.shuffle(main)
    sides=events(row.question)
    documents=[]
    for pid in main:
        source=posts.loc[pid]
        # Both event phrases are observable at training and inference time.
        text=clipping(source.text,' '.join(sides),300 if pid in annotated else 160)
        documents.append({'id':pid,'date':str(source.date),'text':text})
    return {'qid':qid,'question':row.question,'date':row.asked_at,'format':row.answer_format,
            'unit':row.unit,'posts':documents}


def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('--fold',type=int,default=0,choices=range(4))
    parser.add_argument('--student-fold',type=int,default=0,choices=range(4))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    fit,held=list(GroupKFold(4).split(train,groups=groups))[args.fold]
    assert set(groups.iloc[fit]).isdisjoint(groups.iloc[held])
    archived=json.loads((root/f'kaggle/four-output/four-ids-{args.student_fold}.json').read_text())
    excluded=set(groups.loc[archived])
    rng=np.random.default_rng(8633+args.fold)
    eligibility=[q for q in train.index[fit] if train.at[q,'answer_format']=='number'
                 and train.at[q,'level']!='light' and gold[q]['_G'] and groups.at[q] not in excluded]
    tags={q:status(q) for q in eligibility}
    selection=[]
    for kind,count in [('duration',24),('number',24)]:
        candidates=[q for q in eligibility if tags[q][0]==kind and not tags[q][1]]
        random_order=rng.permutation(candidates).tolist()
        # Prioritize questions missed by the student and without a checked formula.
        ranked=sorted(random_order,key=lambda q:tags[q][2])
        selection.extend(ranked[:count])
    remainder=rng.permutation([q for q in eligibility if q not in selection]).tolist()
    remainder.sort(key=lambda q:(tags[q][1],tags[q][2]))
    selection.extend(remainder[:48-len(selection)])
    rows=[pack(q,rng) for q in rng.permutation(selection)]
    assert all(r['qid'] in train.index[fit] and len(r['posts']) for r in rows)
    assert all(groups.at[r['qid']] not in excluded for r in rows)
    assert all(p['date']<=r['date'] for r in rows for p in r['posts'])
    with ZipFile(args.output,'w',ZIP_DEFLATED) as archive:
        archive.write(root/'colab_moe_pilot.py','pilot.py')
        archive.write(root/'queue_colab_teaching.py','launch_teaching.py')
        archive.write(root/'kaggle/program-four/calculate.py','calculate.py')
        archive.write(data/'submission.py','submission.py')
        archive.writestr('held.json',json.dumps(rows,ensure_ascii=False))
    args.output.chmod(0o600)
    with args.output.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    print(len(rows),'training-only questions, missed by student',
          sum(not tags[r['qid']][1] for r in rows),'checksum',digest,flush=True)


if __name__=='__main__':
    run()

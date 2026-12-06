"""Measure the held-story estimate of the fixed three-expert test routing rule."""
from collections import defaultdict
from hashlib import file_digest,sha256
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
root=next(inputs.rglob('specialists-input.json')).parent/'reference/2b/overnight'
data=next(inputs.rglob('qwen-nf4')).parent/'data'
sys.path.insert(0,str(data))
import score,submission

def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index('qid')
    assert frame.index.is_unique
    return frame

def bucket(qid):
    return int.from_bytes(sha256(('2b-yesno-v1:' + qid).encode()).digest()[:8], 'big') % 4

def digest(path):
    with path.open('rb') as binary:
        return file_digest(binary,'sha256').hexdigest()

train,test=[read(data/f'{s}.csv') for s in ('train','test')]
groups=read(data/'train_groups.csv').group
articles=pd.read_parquet(data/'corpus.parquet',columns=['post_id','date']).set_index('post_id').date.astype(str)
base=pd.concat([read(root/f'numeric-archive{s}.csv') for s in ('-oof','')])
questions=pd.concat([train,test])
base=base.loc[questions.index]
result=base.copy()
arch=next(inputs.rglob('four-ids-0.json')).parent
source=next(inputs.rglob('routed-fold-0.csv')).parent
expert2=next(inputs.rglob('yesno-cpu-test.csv'))
assert digest(expert2)==json.loads(expert2.with_name('yesno-cpu-test-manifest.json').read_text())['sha256']
shas={}
fold_report=[]
held_folds=[json.loads((arch/f'four-ids-{k}.json').read_text()) for k in range(4)]
all_ids=[qid for fold in held_folds for qid in fold]
assert len(all_ids)==len(set(all_ids)) and set(all_ids)==set(train.index)
for k,held_all in enumerate(held_folds):
    assert len(held_all)==200 and set(groups.loc[held_all]).isdisjoint(groups.loc[train.index.difference(held_all)])
    held=[q for q in held_all if train.at[q,'answer_format']=='yesno']
    testing=[q for q in test.index if test.at[q,'answer_format']=='yesno' and bucket(q)==k]
    if k==3:
        fold_report.append(dict(fold=k, held=len(held), test=len(testing), unchanged=True))
        continue
    part=read(source/f'routed-fold-{k}.csv')
    assert set(part.index)==set(held+([] if k==2 else testing))
    result.loc[part.index]=part
    if k==2:
        result.loc[testing]=read(expert2).loc[testing]
    shas[str(k)]=json.loads((source/f'routed-fold-{k}.json').read_text())
    fold_report.append(dict(fold=k,held=len(held),test=len(testing)))
assert len(train)==800 and len(test)==400
def validate(file,part,suffix):
    actual=read(file)
    assert list(actual.columns)==['answer','evidence'] and actual.index.equals(part.index)
    assert actual.answer.ne('').all() and not actual.answer.str.lower().isin(['nan','inf','+inf','-inf']).any()
    assert not submission.validate_rows(submission.read_csv(file,['qid','answer','evidence'],exact=True),submission.read_csv(data/('train.csv' if suffix else 'test.csv'),['qid','answer_format']),set(articles.index))
    assert all(articles.at[int(p)]<=part.at[q,'asked_at'] for q,row in actual.iterrows() for p in row.evidence.split())

def write_checked(table,stem):
    for part,suffix in ((train,'-oof'),(test,'')):
        file=out/f'{stem}{suffix}.csv'
        table.loc[part.index].to_csv(file)
        validate(file,part,suffix)

write_checked(result,'yesno-routed')
assert read(data/'sample_submission.csv').index.equals(test.index)
labels=score.load_gold([str(data/'train.csv')])
blocks=defaultdict(lambda:np.zeros(2))
def outcome(row,table):
    q=row['id']
    return score.score_item(row,dict(answer=table.at[q,'answer'],evidence=table.at[q,'evidence'].split()))
s0,s1=[],[]
for item in labels:
    a,b=outcome(item,base),outcome(item,result)
    s0.append(a)
    s1.append(b)
    blocks[groups.at[item['id']]]+=item['_w']*np.array([1.,b['s']-a['s']])
cells=np.asarray(list(blocks.values()))
boot=cells[np.random.default_rng(42).integers(len(cells),size=(4000,len(cells)))].sum(1)
report=dict(n=len(train),test=len(test),stories=len(blocks),router='sha256 first 8 bytes big endian mod 4; prefix 2b-yesno-v1:',folds=fold_report,base=score.total(s0),candidate=score.total(s1),ci=(100*np.quantile(boot[:,1]/boot[:,0],[.025,.975])).tolist(),test_changed_answers=int(result.loc[test.index].answer.ne(base.loc[test.index].answer).sum()),test_changed_evidence=int(result.loc[test.index].evidence.ne(base.loc[test.index].evidence).sum()),sha256=digest(out/'yesno-routed.csv'),oof_sha256=digest(out/'yesno-routed-oof.csv'),components=shas,fold2_test_sha256=digest(expert2))
for row in fold_report:
    ids=set(json.loads((arch/f"four-ids-{row['fold']}.json").read_text()))
    old=[entry for entry in s0 if entry['qid'] in ids]
    new=[entry for entry in s1 if entry['qid'] in ids]
    row['all_base']=score.total(old)
    row['all_candidate']=score.total(new)
    row['yesno_base']=score.total([e for e in old if train.at[e['qid'],'answer_format']=='yesno'])
    row['yesno_candidate']=score.total([e for e in new if train.at[e['qid'],'answer_format']=='yesno'])
(out/'yesno-routed-metrics.json').write_text(json.dumps(report,indent=2))
print(report,flush=True)

merged_dir=next(inputs.rglob('merged-metrics.json')).parent
origin=json.loads((merged_dir/'merged-metrics.json').read_text())
pinned={'train':'aba1bd03e43f55e45af5be2727927f89ea053df54632e992627b8f0b1fbdc346',
        'test':'eb9f322221d98a37ba61f46e26cfa1ca750f875563a86b3e3d4e686fdef9e07a'}
pieces=[]
for part,name,suffix in ((train,'train','-oof'),(test,'test','')):
    path=merged_dir/f'merged-evidence{suffix}.csv'
    assert digest(path)==origin[name]['sha256']==pinned[name]
    validate(path,part,suffix)
    pieces.append(read(path))
merged=pd.concat(pieces).loc[questions.index]
combined=merged.copy()
yesno=questions.index[questions.answer_format.eq('yesno')]
combined.loc[yesno]=result.loc[yesno]
write_checked(combined,'yesno-routed-merged')
blocks=defaultdict(lambda:np.zeros(2))
old,new=[],[]
for item in labels:
    a,b=outcome(item,merged),outcome(item,combined)
    old.append(a)
    new.append(b)
    blocks[groups.at[item['id']]]+=item['_w']*np.array([1.,b['s']-a['s']])
cells=np.asarray(list(blocks.values()))
boot=cells[np.random.default_rng(42).integers(len(cells),size=(4000,len(cells)))].sum(1)
assert abs(score.total(old)-origin['CV'])<1e-8
summary=dict(base=score.total(old),candidate=score.total(new),n=len(train),test=len(test),stories=len(blocks),
    paired_ci=(100*np.quantile(boot[:,1]/boot[:,0],[.025,.975])).tolist(),
    test_changed_answers=int(combined.loc[test.index].answer.ne(merged.loc[test.index].answer).sum()),
    test_changed_evidence=int(combined.loc[test.index].evidence.ne(merged.loc[test.index].evidence).sum()),
    sha256=digest(out/'yesno-routed-merged.csv'),oof_sha256=digest(out/'yesno-routed-merged-oof.csv'),
    merged_hashes=pinned,yesno_routed_sha256=report['sha256'])
(out/'yesno-routed-merged-metrics.json').write_text(json.dumps(summary,indent=2))
print(summary,flush=True)

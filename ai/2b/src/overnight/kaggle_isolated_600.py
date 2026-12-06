import json
import hashlib
from pathlib import Path
import sys
import zipfile
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
official=next(inputs.rglob('qwen-nf4')).parent/'data'
sys.path.insert(0,str(official))
import score, submission
archive=next(inputs.rglob('isolated-readers.zip'),None)
if archive:
    root=Path('/kaggle/temp/pure-baseline')
    with zipfile.ZipFile(archive) as z:
        assert all(Path(n).parts[0]=='reference' and '..' not in Path(n).parts for n in z.namelist())
        z.extractall(root)
    data=root/'reference/2b/data'
else:
    data=next(p.parent for p in inputs.rglob('train_groups.csv') if 'nto-2b-isolated-fold' in p.parts and p.parent.name=='data')
base=data.parent

def read(p):
    return pd.read_csv(p,dtype=str,keep_default_na=False).set_index('qid')
fit,held=map(read,[data/'train.csv',data/'test.csv'])
groups=read(official/'train_groups.csv').group
assert len(fit)==600 and len(held)==200 and 'answer' not in held and set(fit.index).isdisjoint(held.index)
assert set(groups.loc[fit.index]).isdisjoint(groups.loc[held.index])
inputs_used=[]
names=[]
train_readers=[]
held_readers=[]
for p in sorted(base.parent.rglob('*-oof.csv')):
    stem=p.name.removesuffix('-oof.csv')
    a,b=read(p),read(p.with_name(stem+'.csv'))
    assert set(a.index)==set(fit.index) and a.index.is_unique and set(b.index)==set(held.index) and b.index.is_unique
    train_readers.append(a.loc[fit.index])
    held_readers.append(b.loc[held.index])
    names.append(stem)
    inputs_used.append({'reader':stem,'training_oof_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'held_sha256':hashlib.sha256(p.with_name(stem+'.csv').read_bytes()).hexdigest()})
assert len(names)==13
def design(q,readers):
    features=[]
    for i,r in enumerate(q.itertuples()):
        fmt=r.answer_format
        answers=[score.norm(x.answer.iat[i],fmt)[0] for x in readers]
        docs=[x.evidence.iat[i].split() for x in readers]
        for j,(answer,ev) in enumerate(zip(answers,docs)):
            votes=[score.correct(answer,c,fmt) for c in answers]
            overlap=[len(set(ev[:3]) & set(d[:3])) for d in docs]
            features.append([*(j==k for k in range(len(names))),*(fmt==v for v in ('choice','status','yesno','number','date')),
                             len(r.question),len(ev),answer in score.SPECIAL,*(answer==a for a in ('yes','no','no_info','promised')),
                             *votes,sum(votes),*overlap,np.mean(overlap)])
    return np.asarray(features)
train_gold={g['id']:g for g in score.load_gold([str(data/'train.csv')])}
def prediction(frame,q):
    return dict(answer=frame.at[q,'answer'],evidence=frame.at[q,'evidence'].split())
y=[score.score_item(train_gold[q],prediction(frame,q))['s'] for q in fit.index for frame in train_readers]
w=np.repeat([train_gold[q]['_w'] for q in fit.index],len(names))
model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=8,min_samples_leaf=65,l2_regularization=7,random_state=42).fit(design(fit,train_readers),y,sample_weight=w/w.mean())
est=model.predict(design(held,held_readers)).reshape(len(held),len(names))
prior=read(next(inputs.rglob('reserved-final.csv'))).loc[held.index]
shadow=read(next(inputs.rglob('shadow-trained.csv'))).loc[held.index]
result=prior.copy()
committee=prior.copy()
for i,q in enumerate(held.index):
    j=int(est[i].argmax())
    result.loc[q]=held_readers[j].loc[q,['answer','evidence']]
    if result.at[q,'answer']==shadow.at[q,'answer'] and est[i,j]>.48:
        evidence=list(dict.fromkeys([*result.at[q,'evidence'].split()[:2],*shadow.at[q,'evidence'].split()[:2],*prior.at[q,'evidence'].split()]))[:5]
        committee.loc[q]=result.at[q,'answer'],' '.join(evidence)
evidence_consensus=shadow.copy()
for key in held.index:
    label=shadow.at[key,'answer']
    if label in ('no_info','skip'):
        continue
    ranked={}
    for frame,weight in [(shadow,2.),(prior,1.),(result,1.)]:
        if frame.at[key,'answer']!=label:
            continue
        for rank,pid in enumerate(frame.at[key,'evidence'].split()):
            ranked[pid]=ranked.get(pid,0.)+weight/(2+rank)
    evidence_consensus.at[key,'evidence']=' '.join(sorted(ranked,key=ranked.get,reverse=True)[:5])
frames={'isolated_final':prior,'isolated_shadow':shadow,'isolated_selector':result,'isolated_agreement':committee,'evidence_consensus':evidence_consensus}
# Reserved answers enter only after every prediction is fixed.
gold={g['id']:g for g in score.load_gold([str(official/'train.csv')])}
weights=np.array([gold[q]['_w'] for q in held.index])
dates=pd.read_parquet(official/'corpus.parquet',columns=['date','post_id']).set_index('post_id').date
metrics={}
for name,frame in frames.items():
    path=out/f'{name}.csv'
    frame.to_csv(path)
    assert not submission.validate_rows(submission.read_csv(path,['qid','answer','evidence'],exact=True),submission.read_csv(data/'test.csv',['qid','answer_format']),set(dates.index))
    assert all(str(dates.at[int(p)])<=held.at[q,'asked_at'] for q in frame.index for p in frame.at[q,'evidence'].split())
    values=np.array([score.score_item(gold[q],prediction(frame,q))['s'] for q in held.index])
    if name=='isolated_final':
        original=values
    df=pd.DataFrame({'w':weights,'delta':(values-original)*weights},index=held.index).groupby(groups).sum().to_numpy()
    samples=df[np.random.default_rng(42).integers(len(df),size=(10000,len(df)))].sum(1)
    metrics[name]={'score':float(100*np.average(values,weights=weights)),'ci_vs_isolated_final':(100*np.quantile(samples[:,1]/samples[:,0],[.025,.975])).tolist(),'changed':int(frame.ne(prior).any(axis=1).sum())}
latest=read(next(inputs.rglob('merged-evidence-oof.csv'))).loc[held.index]
shadow_values=np.array([score.score_item(gold[q],prediction(shadow,q))['s'] for q in held.index])
for name,frame in frames.items():
    values=np.array([score.score_item(gold[q],prediction(frame,q))['s'] for q in held.index])
    df=pd.DataFrame({'w':weights,'delta':(values-shadow_values)*weights},index=held.index).groupby(groups).sum().to_numpy()
    samples=df[np.random.default_rng(42).integers(len(df),size=(10000,len(df)))].sum(1)
    metrics[name]['ci_vs_isolated_shadow']=(100*np.quantile(samples[:,1]/samples[:,0],[.025,.975])).tolist()
metrics['ordinary_oof_59_13_same_questions_descriptive_only']=float(100*np.average([score.score_item(gold[q],prediction(latest,q))['s'] for q in held.index],weights=weights))
(out/'pure-metrics.json').write_text(json.dumps(metrics,indent=2))
(out/'lineage.json').write_text(json.dumps(dict(fit_qids=list(fit.index),held_qids=list(held.index),fit_stories=sorted(set(groups.loc[fit.index])),held_stories=sorted(set(groups.loc[held.index])),isolated_sources=inputs_used,producers=['shukuku/nto-2b-isolated-fold','shukuku/nto-2b-reserved-answer-check'],latest_oof_role='descriptive only; no effect on models'),indent=2))
print(metrics)

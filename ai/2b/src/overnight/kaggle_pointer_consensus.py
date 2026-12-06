"""Cross-fit evidence and answer selection across two quantizations and source orders."""
from collections import defaultdict
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
src=Path('/kaggle/input');dst=Path('/kaggle/working')
root=next(src.rglob('specialists-input.json')).parent/'reference/2b/overnight'
data=next(src.rglob('qwen-nf4')).parent/'data'
sys.path[:0]=[str(root),str(data)]
import score,submission
from split_by_ids import reader_folds
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False).set_index('qid')
train,test=[read(data/f'{k}.csv') for k in ('train','test')]
q=pd.concat([train,test])
names=['merged-evidence','yesno-routed-merged','iq2-pointer-merged']
balanced=next(src.rglob('counterbalanced-merged.csv'),None)
if balanced:names.append('counterbalanced-merged')
def pair(name):
    t=next(src.rglob(name+'.csv'));return pd.concat([read(t.with_name(name+'-oof.csv')),read(t)]).loc[q.index]
models=[pair(k) for k in names];base=models[1]
groups=read(data/'train_groups.csv').group.loc[train.index]
gold={r['id']:r for r in score.load_gold([str(data/'train.csv')])}
dates=pd.read_parquet(data/'corpus.parquet',columns=['date','post_id']).set_index('post_id').date.astype(str)
folds=reader_folds(train,groups,next(src.rglob('four-ids-0.json')).parent)
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
def combine(i):
    incumbent=base.iloc[i];old=list(map(str,incumbent.evidence.split()))
    if q.answer_format.iat[i]!='yesno':return [(incumbent.answer,incumbent.evidence)]*4
    answers=[m.answer.iat[i] for m in models]
    lists=[m.evidence.iat[i].split() for m in models]
    # Alternative references receive support from distinct model families.
    groups_of_views=[[0],[1]+([3] if balanced else []),[2]]
    def candidates(ans):
        totals=defaultdict(float)
        for group in groups_of_views:
            views=[j for j in group if answers[j]==ans]
            for j in views:
                for r,p in enumerate(lists[j]):
                    totals[p]+=1/((r+1)*len(views))
        return sorted(totals,key=totals.get,reverse=True)
    rep=candidates(incumbent.answer)
    reordered=list(dict.fromkeys([*rep,*old]))[:5] if incumbent.answer!='no_info' else []
    # Keep the original first citation and use agreement only for later positions.
    tail=list(dict.fromkeys([*old[:1],*reordered,*old]))[:5]
    consistent=(answers[2]==answers[0] and answers[0]!=incumbent.answer)
    if balanced:consistent=consistent and answers[3]==answers[0]
    new=answers[0] if consistent else incumbent.answer
    return [(incumbent.answer,incumbent.evidence),(incumbent.answer,' '.join(reordered)),
            (incumbent.answer,' '.join(tail)),(new,' '.join(candidates(new)[:5]) if new!='no_info' else '')]
options=[combine(i) for i in range(len(q))]
def grade(g,p):return score.score_item(g,{'answer':p[0],'evidence':p[1].split()})['s']
y=np.array([[grade(gold[k],p) for p in options[i]] for i,k in enumerate(train.index)])
w=np.array([gold[k]['_w'] for k in train.index]);out=base.copy();stats=[]
for fit,held in folds:
    block=pd.DataFrame((y[fit]-y[fit,:1])*w[fit,None],index=train.index[fit]).groupby(groups).sum()
    delta=block.to_numpy();means=delta.sum(0)
    # Discount uncertain utility of learning a policy from relatively few changed stories.
    penalty=.5*np.sqrt(np.square(delta).sum(0))
    pick=int((means-penalty).argmax());stats.append(dict(pick=pick,fit_delta=means.tolist()))
    for i in held:out.loc[q.index[i],['answer','evidence']]=options[i][pick]
v=np.array([grade(gold[k],(out.at[k,'answer'],out.at[k,'evidence'])) for k in train.index])
blocks=pd.DataFrame({'weight':w,'delta':(v-y[:,0])*w},index=train.index).groupby(groups).sum().to_numpy()
bs=blocks[np.random.default_rng(42).integers(len(blocks),size=(4000,len(blocks)))].sum(1)
report=dict(base=float(np.average(y[:,0],weights=w)*100),score=float(np.average(v,weights=w)*100),folds=stats,inputs=names,ci=(100*np.quantile(bs[:,1]/bs[:,0],[.025,.975])).tolist())
for f,rows,s in [('train',train,'-oof'),('test',test,'')]:
    p=dst/f'consensus{s}.csv';out.loc[rows.index].to_csv(p)
    assert not submission.validate_rows(submission.read_csv(p,['qid','answer','evidence'],exact=True),submission.read_csv(data/f'{f}.csv',['qid','answer_format']),set(dates.index))
    assert all(dates.at[int(pid)]<=rows.at[k,'asked_at'] for k,r in out.loc[rows.index].iterrows() for pid in r.evidence.split())
    if f=='test':assert read(p).index.equals(read(data/'sample_submission.csv').index)
    report[f]={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'changed':int(out.loc[rows.index].ne(base.loc[rows.index]).any(axis=1).sum())}
(dst/'consensus-metrics.json').write_text(json.dumps(report,indent=2))

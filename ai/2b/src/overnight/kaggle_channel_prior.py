"""Estimate source reliability on other stories at comparable retrieval ranks."""
from pathlib import Path
from collections import Counter, defaultdict
import json, sys, hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

inputs=Path('/kaggle/input')
dst=Path('/kaggle/working')
root=next(inputs.rglob('specialists-input.json')).parent/'reference/2b/overnight'
data=next(inputs.rglob('qwen-nf4')).parent/'data'
sys.path[:0]=[str(root),str(data)]
import score,submission
from split_by_ids import reader_folds
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False).set_index('qid')
train,test=[read(data/f'{part}.csv') for part in ('train','test')]
q=pd.concat([train,test])
base=pd.concat([read(next(inputs.rglob('yesno-routed-merged'+s+'.csv'))) for s in ('-oof','')]).loc[q.index]
posts=pd.read_parquet(data/'corpus.parquet',columns=['date','post_id','channel','channel_type']).set_index('post_id')
groups=read(data/'train_groups.csv').group.loc[train.index]
gold={r['id']:r for r in score.load_gold([str(data/'train.csv')])}
banks=[json.loads((root/'checks'/f'{name}-search-lists.json').read_text()) for name in ('planned','passage')]
folds=reader_folds(train,groups,next(inputs.rglob('four-ids-0.json')).parent)
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
def design(k):
    old=list(map(int,base.at[k,'evidence'].split()))
    if not old:return []
    lists=[b[k]['rank'][:12] for b in banks]
    choices=list(dict.fromkeys([*old,*[p for ls in lists for p in ls]]))
    rows=[]
    for p in choices:
        assert str(posts.at[p,'date'])<=q.at[k,'asked_at']
        r=old.index(p) if p in old else 5
        both=sum(p in ls[:5] for ls in lists)
        age=(pd.Timestamp(q.at[k,'asked_at'])-pd.Timestamp(posts.at[p,'date'])).days
        context=(r,both,min(3,age//60))
        ch,ty=map(str,posts.loc[p,['channel','channel_type']])
        features=[('rank',r),('context',context),('type',ty,r),('format_type',q.at[k,'answer_format'],ty,r),('channel',ch,r),('channel_type_context',ty,context),('channel_format',ch,q.at[k,'answer_format'])]
        rows.append((p,features,r,both))
    return rows
rows=[design(k) for k in q.index]
def learn(indices):
    table=defaultdict(Counter)
    for i in indices:
        k=q.index[i];targets=set(gold[k]['_G'])
        # Give each story one total vote per feature and question, sharing weight between retrieved articles.
        seen=Counter(key for _,keys,_,_ in rows[i] for key in keys)
        for p,keys,_,_ in rows[i]:
            for key in keys:
                w=1/seen[key]
                table[key]['n']+=w;table[key]['y']+=w*(p in targets)
    return table
def ranked(i,table,strength):
    def sm(key,parent,shrink):
        v=table.get(key,{})
        return (v.get('y',0)+shrink*parent)/(v.get('n',0)+shrink)
    vals=[]
    for p,keys,r,both in rows[i]:
        prior=sm(keys[0],.1,10)
        attr=sm(keys[1],prior,16)
        ty=sm(keys[2],prior,20)
        fmt=sm(keys[3],ty,24);channel=sm(keys[4],ty,20)
        source=.4*sm(keys[5],ty,22)+.4*channel+.2*sm(keys[6],fmt,30)
        value=attr+strength*(source-prior)
        vals.append((value,p))
    return [p for _,p in sorted(vals,key=lambda z:-z[0])[:5]]
def refs(i,t,s):
    if s==0:return base.evidence.iat[i]
    return ' '.join(map(str,ranked(i,t,s)))
def gain(i,ev):
    k=q.index[i];g=gold[k];ans=base.answer.iat[i]
    def val(txt):return score.score_item(g,{'answer':ans,'evidence':txt.split()})['s']
    return g['_w']*(val(ev)-val(base.evidence.iat[i]))
out=base.copy();audit=[]
for fit,held in folds:
    candidates=(0.,.35,1.)
    gfit=groups.iloc[fit].to_numpy()
    utilities=np.zeros((3,3))
    for j,(inner,valid) in enumerate(GroupKFold(3).split(fit,groups=gfit)):
        tab=learn(fit[inner])
        for h,s in enumerate(candidates):
            utilities[j,h]=sum(gain(i,refs(i,tab,s)) for i in fit[valid])
    winner=int(utilities.sum(0).argmax());choice=candidates[winner] if sum(utilities[:,winner]>0)>=2 else 0.
    tab=learn(fit)
    for i in held:out.at[q.index[i],'evidence']=refs(i,tab,choice)
    audit.append(dict(choice=choice,inner=utilities.tolist()))
delta=np.array([gain(i,out.evidence.iat[i]) for i in range(len(train))])
w=np.array([gold[k]['_w'] for k in train.index])
blocks=pd.DataFrame({'weight':w,'delta':delta},index=train.index).groupby(groups).sum().to_numpy()
bootstrap=blocks[np.random.default_rng(42).integers(len(blocks),size=(4000,len(blocks)))].sum(1)
s0=score.total([score.score_item(gold[k],dict(answer=base.at[k,'answer'],evidence=base.at[k,'evidence'].split())) for k in train.index])
metrics=dict(base=s0,score=s0+100*delta.sum()/w.sum(),ci=(100*np.quantile(bootstrap[:,1]/bootstrap[:,0],[.025,.975])).tolist(),folds=audit,changed=int(out.loc[test.index].evidence.ne(base.loc[test.index].evidence).sum()))
for part,ids,s in [('train',train.index,'-oof'),('test',test.index,'')]:
    path=dst/f'channel{s}.csv';out.loc[ids].to_csv(path)
    assert not submission.validate_rows(submission.read_csv(path,['qid','answer','evidence'],exact=True),submission.read_csv(data/f'{part}.csv',['qid','answer_format']),set(posts.index))
    if part=='test':
        assert read(path).index.equals(read(data/'sample_submission.csv').index)
        metrics['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
(dst/'channel-metrics.json').write_text(json.dumps(metrics,indent=2))

"""Use official annotated example types to estimate conditional reader quality."""
from pathlib import Path
import json,re,sys,hashlib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
I=Path('/kaggle/input');out=Path('/kaggle/working')
S=next(I.rglob('specialists-input.json')).parent/'reference/2b/overnight'
D=next(I.rglob('qwen-nf4')).parent/'data'
A=next(I.rglob('factorized-input.json')).parent/'alternatives'
sys.path[:0]=[str(S),str(D)]
import submission,score
from split_by_ids import reader_folds
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False).set_index('qid')
train,test=[read(D/f'{s}.csv') for s in ('train','test')]
q=pd.concat([train,test]);g=read(D/'train_groups.csv').group.loc[train.index]
gold={v['id']:v for v in score.load_gold([str(D/'train.csv')])}
def reader(p):
    return pd.concat([read(p.with_name(p.stem+s+'.csv')) for s in ('-oof','')]).loc[q.index]
models=[reader(next(I.rglob('yesno-routed-merged.csv')))]
seen=set()
for p in sorted(A.glob('*-oof.csv')):
    model=reader(p.with_name(p.name[:-8]+'.csv'))
    fingerprint=hashlib.sha256(model.to_csv().encode()).digest()
    if fingerprint not in seen:models.append(model);seen.add(fingerprint)
examples=next(I.rglob('examples_gold.jsonl'))
types={r['id']:r['type'] for s in examples.read_text().splitlines() if s.strip() for r in [json.loads(s)]}
assert set(types)<=set(train.index)
emb=next(I.rglob('portable-evaluation.json')).parent/'reference/2b/e5-vectors.npy'
v=np.asarray(np.load(emb,mmap_mode='r')[:len(q)],dtype='float32')
features=q.question.str.replace(r'\d+',' число ',regex=True).str.replace(r'«[^»]+»',' объект ',regex=True).tolist()
fmt=q.answer_format.to_numpy(); unit=q.unit.to_numpy();indices=np.arange(len(q))
def matrix(fit,query):
    tf=TfidfVectorizer(analyzer='char',ngram_range=(3,5),sublinear_tf=True,min_df=2,dtype=np.float32).fit([features[i] for i in fit])
    all_v=tf.transform(features)
    proto=np.array([i for i in fit if q.index[i] in types],dtype=int)
    assert len(proto)>0
    sim=.55*(all_v[query]@all_v[proto].T).toarray()+.45*v[query]@v[proto].T
    sim+=.10*(unit[query,None]==unit[proto][None,:])
    # Never label a training example by itself or by another example from that story.
    story={q.index[i]:g.iat[i] for i in fit}
    same=np.array([[story.get(q.index[i],None)==g.iat[j] for j in proto] for i in query])
    sim[(fmt[query,None]!=fmt[proto][None,:])|same]=-5
    types_out=[]
    for row in sim:
        j=row.argmax()
        types_out.append(types[q.index[proto[j]]] if row[j]>0 else '')
    return np.array(types_out)
def quality(table):
    return np.array([score.score_item(gold[k],dict(answer=table.at[k,'answer'],evidence=table.at[k,'evidence'].split()))['s'] for k in train.index])
Y=np.stack([quality(m) for m in models],1)
W=np.array([gold[k]['_w'] for k in train.index]);Delta=(Y-Y[:,:1])*W[:,None]
def select(fit,predict):
    ind=np.r_[fit,predict];labels=matrix(fit,ind)
    fitlab=labels[:len(fit)]
    selected=[]
    for i,t in zip(predict,labels[len(fit):]):
        local=fit[(fitlab==t)&(fmt[fit]==fmt[i])]
        global_=fit[fmt[fit]==fmt[i]]
        if len(local)<8 or not t:selected.append(0);continue
        # Shrink type-specific improvements towards the same-format mean.
        def sums(rows):
            blocks=pd.DataFrame(Delta[rows],index=train.index[rows]).groupby(g).sum().to_numpy()
            return blocks.sum(0),np.square(blocks).sum(0)
        a,var=sums(local);b,var_b=sums(global_)
        c=.25*W[local].sum()/max(1.,W[global_].sum())
        merit=a+c*b-1.6*(np.sqrt(var)+c*np.sqrt(var_b))
        selected.append(int(merit.argmax()))
    return selected
folds=reader_folds(train,g,next(I.rglob('four-ids-0.json')).parent)+[(np.arange(len(train)),np.arange(len(train),len(q)))]
res=models[0].copy();audit=[]
with threadpool_limits(2):
    for fit,held in folds:
        utility=[]
        for inner,valid in GroupKFold(3).split(fit,groups=g.iloc[fit]):
            idx=fit[valid];p=select(fit[inner],idx)
            utility.append(float(Delta[idx,p].sum()))
        use=sum(v>0 for v in utility)>=2 and sum(utility)>0
        picked=select(fit,held) if use else np.zeros(len(held),int)
        for i,j in zip(held,picked):res.iloc[i]=models[j].iloc[i]
        audit.append(dict(use=use,utility=utility,alternatives=int(np.count_nonzero(picked))))
delta=(quality(res)-Y[:,0])*W
blocks=pd.DataFrame({'weight':W,'delta':delta},index=train.index).groupby(g).sum().to_numpy()
b=blocks[np.random.default_rng(42).integers(len(blocks),size=(4000,len(blocks)))].sum(1)
report=dict(base=float(np.average(Y[:,0],weights=W)*100),score=float(np.average(quality(res),weights=W)*100),folds=audit,ci=(100*np.quantile(b[:,1]/b[:,0],[.025,.975])).tolist(),examples=len(types),distinct_types=len(set(types.values())),readers=len(models))
dates=pd.read_parquet(D/'corpus.parquet',columns=['date','post_id']).set_index('post_id').date.astype(str)
for part,rows,s in [('train',train,'-oof'),('test',test,'')]:
    p=out/f'typed{s}.csv';res.loc[rows.index].to_csv(p)
    assert not submission.validate_rows(submission.read_csv(p,['qid','answer','evidence'],exact=True),submission.read_csv(D/f'{part}.csv',['qid','answer_format']),set(dates.index))
    assert all(dates.at[int(pid)]<=rows.at[k,'asked_at'] for k,r in res.loc[rows.index].iterrows() for pid in r.evidence.split())
    if part=='test':assert read(p).index.equals(read(D/'sample_submission.csv').index)
    report[part]={'changed':int(res.loc[rows.index].ne(models[0].loc[rows.index]).any(axis=1).sum()),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
(out/'typed-metrics.json').write_text(json.dumps(report,indent=2))

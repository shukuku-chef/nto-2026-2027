"""Fit a conditional latent-pair model to elapsed-time answers and cited sources."""
from collections import Counter
from datetime import date
from functools import lru_cache
import hashlib,json,re,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

C=Path('/content')
I=C/'nto-fourth-linear/assets'
W=C/'pool-latent-results'
W.mkdir(exist_ok=True)
S=I/'reference/2b/overnight'
D=S/'data'
B=C/'nto-frontier'
R=C/'pool-followup-results'
sys.path[:0]=[str(C/'pool-latent'),str(B),str(S),str(D)]
import score,submission
from compact_pointer import events,operator
from quantities import dates
from focus_grounding import stems
from split_by_ids import reader_folds
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False).set_index('qid')
base=pd.concat([read(R/('pool-followup'+s+'.csv')) for s in ('-oof','')])
train,test=[read(D/f'{x}.csv') for x in ('train','test')]; q=pd.concat([train,test]);base=base.loc[q.index]
groups=read(D/'train_groups.csv').group.loc[train.index]
gold={g['id']:g for g in score.load_gold([str(D/'train.csv')])}
posts=pd.read_parquet(D/'corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
banks=[json.loads((B/f'{s}-search-lists.json').read_text()) for s in ('planned','passage')]
links=json.loads((B/'event-links-candidates.json').read_text())
rare=json.loads((R/'rare-entity-candidates.json').read_text())
@lru_cache(maxsize=24000)
def article(p):
    t=posts.at[p,'text'].lower();pub=date.fromisoformat(str(posts.at[p,'date']))
    mentions=[(d,stems(t[max(0,pos-80):pos+100])) for d,pos,kind in dates(t,pub) if kind in (1,2,3)][:6]
    return pub,stems(t),mentions
def overlap(x,y):return len(x&y)/max(1,len(x))
def same(a,b):return score.correct(score.norm(a,'number')[0],score.norm(b,'number')[0],'number')
def prepare(i):
    k=q.index[i];r=q.iloc[i];op=operator(r.unit)
    if r.answer_format!='number' or not op:return
    if not re.search(r'между|прошл|проше|разниц|от .* до |с момента|со дня|отделя',r.question,re.I):return
    first,last=map(stems,events(r.question));asked=date.fromisoformat(r.asked_at)
    old=base.iloc[i];oldrefs=list(map(int,old.evidence.split()));prior=Counter()
    for rank,w in [(oldrefs,1.2),*[(b[k]['rank'][:24],1.) for b in banks],(links.get(k,[])[:16],.65),(rare.get(k,[])[:16],.75)]:
        for j,p in enumerate(rank):prior[int(p)]+=w/(2+j)
    def candidates(role,other):
        vals=[]
        for p,rank in prior.items():
            pub,text,mentions=article(p);assert pub<=asked
            for day,local,explicit in [(pub,text,False),*[(d,words,True) for d,words in mentions if d<=asked]]:
                feat=[overlap(role,local),overlap(other,local),overlap(role,text),rank,p in oldrefs[:2],explicit,
                      np.log1p(abs((pub-day).days))/6,np.log1p((asked-day).days)/7]
                vals.append((1.3*feat[0]+.5*feat[2]+.45*rank,p,day,feat))
        kept={}
        for val in sorted(vals,key=lambda v:-v[0]):
            kept.setdefault((val[1],val[2]),val)
        return list(kept.values())[:18]
    starts=candidates(first,last);ends=candidates(last,first)
    if re.search('дат[уеы] вопроса|по состоянию на|сегодня',r.question,re.I):
        ends.append((0,None,asked,[0,0,0,0,0,0,0,0]))
    x=[];values=[];proofs=[]
    for _,p,a,f in starts:
        for _,u,b,h in ends:
            if a>=b:continue
            months=(b.year-a.year)*12+b.month-a.month-(b.day<a.day)
            value=(b-a).days if op=='days' else months if op=='months' else months//12
            x.append([*f,*h,f[0]*h[0],min(f[0],h[0]),f[2]*h[2],f[3]*h[3],p==u,u is None,op=='months',
                      op=='years',np.log1p(value)/6,same(value,old.answer),f[5]*h[5]])
            values.append(value);proofs.append(tuple(dict.fromkeys(z for z in (p,u) if z is not None)))
    if not x:return
    values=np.array(values); counts=Counter(values.tolist())
    # Cap the effect of repeatedly citing the same date pair in near-duplicate articles.
    offsets=-.75*np.log([counts[v] for v in values])
    return np.array(x,float),values,proofs,offsets
samples={i:z for i in range(len(q)) if (z:=prepare(i)) is not None}
def train_model(fit):
    records=[]
    for i in fit:
        if i not in samples:continue
        X,v,refs,offset=samples[i];g=gold[q.index[i]];G=set(g['_G'])
        hit=np.array([same(z,g['answer']) for z in v]);ground=np.array([set(ps)<=G for ps in refs])
        if not hit.any():continue
        # The target is a set of valid derivations. Use citations to distinguish
        # operand pairs only if a fully grounded matching pair is actually in the pool.
        target=hit&ground if (hit&ground).any() else hit
        records.append((X,offset,target,np.sqrt(g['_w'])))
    if not records:return None
    def loss(beta):
        value=.5*np.dot(beta,beta); grad=beta.copy()
        for X,offset,target,w in records:
            z=X@beta+offset;log_z=logsumexp(z);log_t=logsumexp(z[target])
            p=np.exp(z-log_z);p[target]-=np.exp(z[target]-log_t)
            grad+=w*(p@X);value+=w*(log_z-log_t)
        return value,grad
    return minimize(loss,np.zeros(records[0][0].shape[1]),jac=True,method='L-BFGS-B',options=dict(maxiter=70)).x
def proposal(i,beta):
    if i not in samples or beta is None:return
    X,values,refs,offset=samples[i];logits=X@beta+offset
    p=np.exp(logits-logsumexp(logits));v,idx=np.unique(values,return_inverse=True)
    probs=np.bincount(idx,weights=p);j=int(probs.argmax());k=q.index[i];old=base.at[k,'answer']
    best=int(v[j])
    if same(best,old):return
    old_p=sum(p1 for val,p1 in zip(v,probs) if same(val,old))
    ids=np.flatnonzero(idx==j);proof=refs[ids[np.argmax(logits[ids])]]
    evidence=' '.join(dict.fromkeys([*map(str,proof),*base.at[k,'evidence'].split()][:])) 
    return str(best),' '.join(evidence.split()[:5]),probs[j]-old_p
def grade(i,a,e):
    return score.score_item(gold[q.index[i]],dict(answer=a,evidence=e.split()))['s']
folds=reader_folds(train,groups,next(I.rglob('four-ids-0.json')).parent)+[(np.arange(len(train)),np.arange(len(train),len(q)))]
res=base.copy();audit=[];levels={}
with threadpool_limits(2):
    for fit,held in folds:
        use=np.array([i for i in fit if i in samples]);margins=(.08,.22,.40)
        gains=np.zeros((3,3))
        for j,(inner,valid) in enumerate(GroupKFold(3).split(use,groups=groups.iloc[use])):
            b=train_model(use[inner])
            for i in use[valid]:
                row=proposal(i,b)
                if row:
                    a,e,margin=row
                    delta=(grade(i,a,e)-grade(i,base.answer.iat[i],base.evidence.iat[i]))*gold[q.index[i]]['_w']
                    gains[j]+=np.array([delta if margin>t else 0 for t in margins])
        idx=gains.sum(0).argmax();threshold=margins[idx] if sum(gains[:,idx]>0)>=2 and gains[:,idx].sum()>0 else 2.
        beta=train_model(use)
        for i in held:
            row=proposal(i,beta)
            if row and row[2]>threshold:res.loc[q.index[i]]=[row[0],row[1]]
        audit.append(dict(fit=len(use),threshold=threshold,inner=gains.tolist()))
for key,ids in [('all',list(range(len(train)))),*[(lv,[i for i in range(len(train)) if train.level.iat[i]==lv]) for lv in ('light','medium','heavy')]]:
    w=np.array([gold[q.index[i]]['_w'] for i in ids]);old=np.array([grade(i,*base.iloc[i]) for i in ids]);new=np.array([grade(i,*res.iloc[i]) for i in ids])
    levels[key]=dict(n=len(ids),baseline=float(100*np.average(old,weights=w)),score=float(100*np.average(new,weights=w)),changes=int(res.iloc[ids].ne(base.iloc[ids]).any(axis=1).sum()))
report=dict(levels=levels,folds=audit,eligible=sum(i<len(train) for i in samples))
for part,rows,s in [('train',train,'-oof'),('test',test,'')]:
    p=W/f'latent-duration{s}.csv';res.loc[rows.index].to_csv(p)
    assert not submission.validate_rows(submission.read_csv(p,['qid','answer','evidence'],exact=True),submission.read_csv(D/f'{part}.csv',['qid','answer_format']),set(posts.index))
    assert all(str(posts.at[int(pid),'date'])<=rows.at[k,'asked_at'] for k,r in res.loc[rows.index].iterrows() for pid in r.evidence.split())
    if part=='test':assert read(p).index.equals(read(D/'sample_submission.csv').index)
    report[part]=dict(n=len(rows),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
(W/'latent-duration-metrics.json').write_text(json.dumps(report,indent=2))

print('NTO_LATENT',json.dumps(report),flush=True)

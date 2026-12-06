"""Find earlier reports sharing an article URL or a distinctive quoted name."""
from collections import Counter,defaultdict
from pathlib import Path
from urllib.parse import urlsplit,unquote
import json,re,sys,math,hashlib
import numpy as np
import pandas as pd
src=Path('/kaggle/input');dst=Path('/kaggle/working')
root=next(src.rglob('specialists-input.json')).parent/'reference/2b/overnight'
data=next(src.rglob('qwen-nf4')).parent/'data'
sys.path[:0]=[str(root),str(data)]
import score,submission
from focus_grounding import stems
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False).set_index('qid')
train,test=[read(data/f'{s}.csv') for s in ('train','test')]
q=pd.concat([train,test])
base=pd.concat([read(next(src.rglob('yesno-routed-merged'+s+'.csv'))) for s in ('-oof','')]).loc[q.index]
posts=pd.read_parquet(data/'corpus.parquet',columns=['date','post_id','text']).set_index('post_id')
dates=posts.date.astype(str).to_dict()
gold={g['id']:g for g in score.load_gold([str(data/'train.csv')])}
groups=read(data/'train_groups.csv').group
banks=[json.loads((root/'checks'/f'{s}-search-lists.json').read_text()) for s in ('planned','passage')]
urls=re.compile(r"(?:https?://|www\.|(?<!\w)t\.me/)[^\s<>«»\"()]+",re.I)
quote=re.compile(r'«([^«»\n]{5,110})»')
word=re.compile(r'[а-яa-z0-9]{2,}',re.I)
def tags(txt):
    keys=set()
    for m in urls.findall(txt):
        u=m.rstrip('.,;!?)]')
        if '://' not in u:u='https://'+u
        try:z=urlsplit(u); host=z.hostname
        except ValueError:continue
        path=unquote(z.path).lower().rstrip('/')
        if not host or not path or (host=='t.me' and not re.fullmatch(r'/[^/]+/\d+',path)):continue
        if not re.search(r'[0-9]|[-_/].{6}',path):continue
        keys.add(('url',host.removeprefix('www.')+path))
    for raw in quote.findall(txt.lower().replace('ё','е')):
        terms=word.findall(raw)
        if 2<=len(terms)<=12:keys.add(('quote',' '.join(terms)))
    return keys
from functools import lru_cache
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from split_by_ids import reader_folds

ranked=json.loads(next(src.rglob('link-candidates.json')).read_text())
vectors=np.load(next(src.rglob('portable-evaluation.json')).parent/'reference/2b/e5-vectors.npy',mmap_mode='r')
corpus=vectors[len(q):]
assert len(corpus)==len(posts)
@lru_cache(maxsize=30000)
def article(pid):
    txt=posts.at[pid,'text']
    return stems(txt),stems(txt[:200]),tags(txt)
def cover(x,y):
    return len(x&y)/max(1,len(x))
def logdate(a,b):
    return math.log1p(abs((pd.Timestamp(a)-pd.Timestamp(b)).days))
rows=[]
for i,row in enumerate(q.itertuples()):
    k=row.Index;old=list(map(int,base.at[k,'evidence'].split()));new=[p for p in ranked[k] if p not in old][:24]
    ids=old+new
    qs=stems(row.question);question_tags=tags(row.question)
    ref=[b[k]['rank'][:24] for b in banks]
    anchor=list(dict.fromkeys([*old[:3],*[p for ls in ref for p in ls[:3]]]))
    X=[]
    for j,p in enumerate(ids):
        assert dates[p]<=row.asked_at
        v=corpus[posts.index.get_loc(p)];terms,head,tg=article(p)
        scores=[];hits=set();time=[];overlap=[]
        for a in anchor:
            if a==p:continue
            ats,_,atg=article(a); h=tg&atg;hits.update(h)
            sim=float(v@corpus[posts.index.get_loc(a)])
            scores.append(sim);overlap.append(cover(terms,ats))
            if h:time.append(logdate(dates[p],dates[a]))
        text=posts.at[p,'text'].casefold();answer=base.at[k,'answer'].casefold()
        X.append([j<len(old),1/(1+j) if j<len(old) else 0,1/(1+j-len(old)) if j>=len(old) else 0,
            *[1/(1+ls.index(p)) if p in ls else 0. for ls in ref],float(v@vectors[i]),cover(qs,terms),cover(qs,head),cover(terms,qs),
            len(hits),sum(t[0]=='url' for t in hits),len(tg&question_tags),min(time,default=10),bool(time),
            max(scores,default=0),np.mean(scores) if scores else 0,max(overlap,default=0),logdate(row.asked_at,dates[p]),len(terms),
            answer in text,*[row.answer_format==s for s in ('number','yesno','date','status','choice')]])
    rows.append((old,new,np.asarray(X,dtype='float32')))
def train_model(fit):
    x=[];y=[];w=[]
    for i in fit:
        old,new,features=rows[i]
        if len(features)==0: continue
        x.append(features);g=gold[q.index[i]];target=set(g['_G'])
        y.extend([p in target for p in old+new]);w.extend([math.sqrt(g['_w'])/math.sqrt(len(features))]*len(features))
    return make_pipeline(StandardScaler(),LogisticRegression(C=.25,max_iter=400,random_state=42)).fit(np.vstack(x),y,logisticregression__sample_weight=np.asarray(w)/np.mean(w))
def proposals(model,held):
    predictions={}
    for i in held:
        old,new,x=rows[i]
        if not new or not old or base.at[q.index[i],'answer'] in ('no_info','skip'):
            predictions[i]=(0,old);continue
        probs=model.predict_proba(x)[:,1]
        ids=old+new
        def utility(order):
            ps=probs[order]
            ap=np.sum(ps*(1+np.r_[0.,ps.cumsum()[:-1]])/np.arange(1,len(ps)+1))/np.clip(probs.sum(),1,5)
            return .3*ap+.22*(1-np.prod(1-ps))
        seq=list(range(len(old))); before=utility(seq); best=(before,old)
        for j in range(len(old),len(ids)):
            for pos in range(min(len(old),4)+1):
                order=(seq[:pos]+[j]+seq[pos:])[:5]
                val=utility(order)
                if val>best[0]:best=(val,[ids[h] for h in order])
        predictions[i]=(best[0]-before,best[1])
    return predictions
def point(i,order):
    k=q.index[i]
    return score.score_item(gold[k],dict(answer=base.at[k,'answer'],evidence=order))['s']
def run():
    folds=reader_folds(train,groups.loc[train.index],next(src.rglob('four-ids-0.json')).parent)
    variants={t:base.copy() for t in ('nested','fixed')}; log=[]
    for fit,held in folds+[(np.arange(len(train)),np.arange(len(train),len(q)))]:
        inner={}
        for a,b in GroupKFold(3).split(fit,groups=groups.loc[q.index[fit]]):
            inner.update(proposals(train_model(fit[a]),fit[b]))
        thresholds=[np.inf,.002,.01,.03]
        def gain(t):
            return sum(gold[q.index[i]]['_w']*(point(i,p)-point(i,rows[i][0])) for i,(v,p) in inner.items() if v>t)
        threshold=max(thresholds,key=gain); log.append('never' if np.isinf(threshold) else threshold)
        for i,(v,p) in proposals(train_model(fit),held).items():
            for n,t in [('nested',threshold),('fixed',.01)]:
                if v>t:variants[n].at[q.index[i],'evidence']=' '.join(map(str,p))
    report={'thresholds':log}
    for name,frame in variants.items():
        stats=Counter();stage=[]
        for i,k in enumerate(train.index):
            g=gold[k];refs=set(g['_G']);o=rows[i][0];n=list(map(int,frame.at[k,'evidence'].split()))
            old=bool(refs&set(o));new=bool(refs&set(n));w=g['_w']
            stats['first_gained']+=new and not old;stats['last_lost']+=old and not new
            stats['recoverable_first']+=not old and bool(refs&set(rows[i][1]))
            stage.append([groups.at[k],w,w*point(i,o),w*point(i,n)])
        totals=pd.DataFrame(stage,columns=['g','w','a','b']).groupby('g').sum().to_numpy()
        boot=totals[np.random.default_rng(42).integers(len(totals),size=(6000,len(totals)))].sum(1)
        item=dict(baseline=100*totals[:,1].sum()/totals[:,0].sum(),score=100*totals[:,2].sum()/totals[:,0].sum(),ci=(100*np.quantile((boot[:,2]-boot[:,1])/boot[:,0],[.025,.975])).tolist(),first=stats)
        for part,subset,s in [('train',train,'-oof'),('test',test,'')]:
            path=dst/f'corpus-link-{name}{s}.csv';pred=frame.loc[subset.index];pred.to_csv(path)
            assert not submission.validate_rows(submission.read_csv(path,['qid','answer','evidence'],exact=True),submission.read_csv(data/f'{part}.csv',['qid','answer_format']),set(posts.index))
            assert all(dates[int(p)]<=subset.at[k,'asked_at'] for k,row in pred.iterrows() for p in row.evidence.split())
            if part=='test': assert pred.index.equals(read(data/'sample_submission.csv').index)
            item[part]=dict(n=len(pred),changed=int(pred.ne(base.loc[subset.index]).any(axis=1).sum()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        report[name]=item
    (dst/'corpus-link-rank-metrics.json').write_text(json.dumps(report,indent=2)); print(report)
with threadpool_limits(3):
    run()

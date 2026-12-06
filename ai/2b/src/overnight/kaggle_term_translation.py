"""Cross-fitted term translation for retrieving corroborating dated publications."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import re
import sys
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from threadpoolctl import threadpool_limits

inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
data=next(inputs.rglob('qwen-nf4')).parent/'data'
root=next(inputs.rglob('specialists-input.json')).parent/'reference/2b/overnight'
source=next(inputs.rglob('factorized-input.json')).parent
emb=next(inputs.rglob('portable-evaluation.json')).parent/'reference/2b/e5-vectors.npy'
sys.path[:0]=[str(root),str(data),str(source)]
import score
import submission
from split_by_ids import reader_folds

def read(path):
    return pd.read_csv(path,keep_default_na=False,dtype=str).set_index('qid')
word=re.compile(r'[а-яa-z0-9]+')
stop=set('это как был была были уже где или для что сколько когда какой какая какие самое самый этом этого после перед этих можно будет так было есть чтобы свой тоже если его нее чем такой'.split())
def terms(text):
    return [w[:6] if len(w)>6 else w for w in word.findall(text.lower().replace('ё','е')) if len(w)>2 and w not in stop]

def top(values,k):
    if not len(values): return np.array([],dtype=int)
    k=min(k,len(values))
    head=np.argpartition(-values,k-1)[:k]
    return np.array(sorted(head,key=lambda j:(-values[j],j)),dtype=int)

def fit_translation(fit,query_terms,gold_docs,group,x):
    seen_q=defaultdict(set)
    seen_t=defaultdict(set)
    for i in fit:
        g=group[i]
        for a in query_terms[i]:seen_q[a].add(g)
        for doc in gold_docs[i]:
            for t in x.indices[x.indptr[doc]:x.indptr[doc+1]]:seen_t[t].add(g)
    qids={a:j for j,a in enumerate(sorted(a for a,s in seen_q.items() if len(s)>=3))}
    tids={t:j for j,t in enumerate(sorted(t for t,s in seen_t.items() if len(s)>=3))}
    target=np.array(list(tids),dtype=int)
    if not qids or not tids: return {}
    df=np.array([len(seen_t[t]) for t in target],dtype='f')
    bg=(df+1)/(df.sum()+len(df))
    pairs=[]
    support=np.zeros((len(qids),len(tids)),dtype=np.uint16)
    group_edges=defaultdict(list)
    for i in fit:
        src=np.array([qids[a] for a in query_terms[i] if a in qids],dtype=int)
        if not len(src): continue
        for doc in gold_docs[i]:
            idx=x.indices[x.indptr[doc]:x.indptr[doc+1]]
            dst=sorted((tids[t] for t in idx if t in tids),key=lambda j:(df[j],j))[:40]
            if not dst: continue
            dst=np.array(dst,dtype=int)
            pairs.append((src,dst))
            group_edges[group[i]].append((src[:,None]*len(tids)+dst).ravel())
    for edges in group_edges.values():
        support.ravel()[np.unique(np.concatenate(edges))]+=1
    allowed=support>=2
    theta=(support.astype('f')+.02)*allowed
    for term,j in qids.items():
        if term in tids: theta[j,tids[term]]+=6
    theta/=np.maximum(theta.sum(1,keepdims=True),1e-8)
    for _ in range(4):
        counts=np.zeros_like(theta)
        for src,dst in pairs:
            ix=np.ix_(src,dst)
            mass=theta[ix]
            counts[ix]+=mass/(mass.sum(0)+.6*len(src)*bg[dst]+1e-10)
        theta=(counts+.25*support)*allowed
        theta/=np.maximum(theta.sum(1,keepdims=True),1e-8)
    translations={}
    for term,j in qids.items():
        weights=theta[j]*(theta[j]/bg)**.40*(support[j]/(support[j]+4))
        if term in tids:weights[tids[term]]=0
        translated=top(weights,8)
        translations[term]=[(int(target[t]),float(weights[t]/max(1e-8,weights.max()))) for t in translated if weights[t]>0]
    return translations

def run():
    train,test=[read(data/f'{part}.csv') for part in ('train','test')]
    questions=pd.concat([train,test])
    base=pd.concat([read(root/f'numeric-archive{s}.csv') for s in ('-oof','')]).loc[questions.index]
    app=base.copy(); ranked=base.copy()
    posts=pd.read_parquet(data/'corpus.parquet',columns=['date','text','post_id'])
    order=np.argsort(posts.date.astype(str).to_numpy(),kind='stable')
    docs=posts.iloc[order].reset_index(drop=True)
    ids=docs.post_id.to_numpy()
    idx={int(p):j for j,p in enumerate(ids)}
    time=docs.date.astype(str).to_numpy()
    cv=CountVectorizer(analyzer=terms,dtype=np.float32)
    x=cv.fit_transform(docs.text).tocsr()
    x.sort_indices()
    postings=x.tocsc()
    lens=np.asarray(x.sum(1)).ravel()
    totals=lens.cumsum(dtype=float)
    qx=cv.transform(questions.question).tocsr()
    query_terms=[np.unique(qx.indices[qx.indptr[i]:qx.indptr[i+1]]) for i in range(len(questions))]
    golden={r['id']:r for r in score.load_gold([str(data/'train.csv')])}
    gold_docs={i:[idx[p] for p in golden[k]['_G'] if time[idx[p]]<=train.at[k,'asked_at']] for i,k in enumerate(train.index)}
    groups=read(data/'train_groups.csv').loc[train.index,'group']
    folds=reader_folds(train,groups,source/'kaggle/four-output')
    folds.append((np.arange(len(train)),np.arange(len(train),len(questions))))
    plans=[json.loads((root/'checks'/f'{s}-search-lists.json').read_text()) for s in ('planned','passage')]
    vectors=np.load(emb,mmap_mode='r')
    assert len(vectors)==len(questions)+len(posts)
    methods=('bm25','e5','expansion','hybrid','translation','hybrid_tail','translation_tail','anchor_tail')
    aggs=defaultdict(lambda:defaultdict(lambda:np.zeros(9)))
    per={}
    for f,(fit,held) in enumerate(folds):
        trans=fit_translation(fit,query_terms,gold_docs,groups.to_numpy(),x)
        print('fold',f,'translated source terms',len(trans),flush=True)
        for st in range(0,len(held),16):
            batch=held[st:st+16]
            similarities=vectors[len(questions):]@np.asarray(vectors[batch],dtype='f').T
            for z,i in enumerate(batch):
                row=questions.iloc[i]
                k=questions.index[i]
                n=np.searchsorted(time,row.asked_at,side='right')
                norm=1.2*(.25+.75*lens[:n]/max(totals[n-1]/n,1))
                bm=np.zeros(n,dtype='f'); extra=np.zeros_like(bm); anchor=np.zeros_like(bm)
                encoded=[]
                def lookup(t):
                    a,b=postings.indptr[t:t+2]
                    ds=postings.indices[a:b]
                    m=np.searchsorted(ds,n)
                    ds=ds[:m]; tf=postings.data[a:a+m]
                    idf=np.log1p((n-m+.5)/(m+.5))
                    return ds,idf,2.2*tf/(tf+norm[ds])
                extra_terms=Counter()
                for t in query_terms[i]:
                    ds,idf,v=lookup(t)
                    bm[ds]+=idf*v
                    encoded.append((idf,t))
                    for nt,p in trans.get(t,[]):
                        if nt not in query_terms[i]:extra_terms[nt]+=(.35+.65*min(idf/6,1))*p
                for _,t in sorted(encoded,reverse=True)[:3]:
                    ds,idf,v=lookup(t)
                    anchor[ds]+=np.minimum(v,1)*idf
                for t,p in extra_terms.most_common(24):
                    ds,idf,v=lookup(t)
                    extra[ds]+=p*idf*v
                clean=lambda arr:arr/max(float(arr.max(initial=0)),1e-8)
                bm25=clean(bm); lex=clean(extra); anc=clean(anchor)
                b=top(bm,48); e=top(similarities[order[:n],z],48)
                translated=top(.60*bm25+.25*lex+.15*anc,48)
                with_anchor=top(.30*bm25+.50*lex+.20*anc,48)
                def fuse(*lists):
                    votes=Counter()
                    for ls in lists:
                        for j,p in enumerate(ls):votes[int(p)]+=1/(12+j)
                    return [i for i,_ in votes.most_common()]
                hybrid=fuse(b,e)
                exp=fuse(*[[idx[p] for p in r[k]['rank'][:48] if time[idx[p]]<=row.asked_at] for r in plans])
                old=[idx[int(p)] for p in base.at[k,'evidence'].split()]
                core=fuse(old,hybrid,exp)[:18]
                def extend(tail):return list(dict.fromkeys([*core,*tail]))[:24]
                lists=[list(b),list(e),list(dict.fromkeys([*exp,*b])),hybrid,list(translated),extend(hybrid),extend(translated),extend(with_anchor)]
                assert all(len(set(ls[:24]))==min(24,n) for ls in lists)
                candidate=[p for p in with_anchor if p not in old and p in set(e[:24]) and p in set(translated[:12]) and anc[p]>0 and lex[p]>.35]
                if candidate and old and base.at[k,'answer'] not in ('skip','no_info'):
                    v=candidate[0]
                    if len(old)<5:
                        app.at[k,'evidence']=' '.join(str(ids[p]) for p in [*old,v])
                    if v in set(e[:10]) and v in set(translated[:5]) and lex[v]>.55:
                        new=list(dict.fromkeys([*old[:3],v,*old[3:]]))[:5]
                        ranked.at[k,'evidence']=' '.join(str(ids[p]) for p in new)
                per[k]=[int(ids[p]) for p in lists[-1]]
                if k not in golden:continue
                g=set(gold_docs[i]); w=golden[k]['_w']
                if not g:continue
                for name,ls in zip(methods,lists):
                    hit=len(g&set(ls[:24]))
                    for band in ('all',golden[k]['level']):
                        one_in_core=len(g&set(core))==1 and len(g)>=2
                        aggs[band][name]+=w*np.array([1.,hit/len(g),hit==len(g),len(g)>=2,hit>=2,hit>0,
                                      len(g)>=2 and hit==len(g),one_in_core,one_in_core and hit>=2])
    out_metrics={'retrieval_k':24,'retrieval':{},'scores':{}}
    for band,by_method in aggs.items():
        out_metrics['retrieval'][band]={m:dict(recall=x[1]/x[0],all=x[2]/x[0],two_or_more=x[4]/max(x[3],1),any=x[5]/x[0],all_given_multi=x[6]/max(x[3],1),two_if_core_had_one=x[8]/max(x[7],1)) for m,x in by_method.items()}
    for name,pred in [('base',base),('append',app),('rank',ranked)]:
        path=out/f'translation-{name}-test.csv'
        pred.loc[test.index].to_csv(path)
        assert pred.loc[test.index].index.equals(read(data/'sample_submission.csv').index)
        assert not submission.validate_rows(submission.read_csv(path,['qid','answer','evidence'],exact=True),submission.read_csv(data/'test.csv',['qid','answer_format']),set(ids))
        assert all(time[idx[int(p)]]<=questions.at[k,'asked_at'] for k,row in pred.iterrows() for p in row.evidence.split())
        oof=out/f'translation-{name}-oof.csv'
        pred.loc[train.index].to_csv(oof)
        rows,metrics=score.run(str(oof),[str(data/'train.csv')])
        if name=='base':before=rows
        differences=defaultdict(lambda:np.zeros(2))
        for a,b in zip(before,rows):
            differences[groups.at[a['qid']]]+=a['w']*np.array([1,b['s']-a['s']])
        blocks=np.array(list(differences.values()))
        boot=blocks[np.random.default_rng(42).integers(len(blocks),size=(2000,len(blocks)))].sum(1)
        out_metrics['scores'][name]=dict(S=metrics['S'],folds=[score.total([rows[i] for i in held]) for _,held in folds[:-1]],CI=(100*np.quantile(boot[:,1]/boot[:,0],[.025,.975])).tolist(),changed_test=int((pred.loc[test.index].evidence!=base.loc[test.index].evidence).sum()))
    (out/'term-translation-metrics.json').write_text(json.dumps(out_metrics,indent=2))
    (out/'term-translation-lists.json').write_text(json.dumps(per))
    print(out_metrics['scores'],flush=True)
with threadpool_limits(3):
    run()

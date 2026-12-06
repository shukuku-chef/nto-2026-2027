"""Look for the opposite calendar event near lags suggested by the current readers."""
from collections import Counter, defaultdict
from datetime import date
import json
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

inputs=Path('/kaggle/input')
out=Path('/kaggle/working')
root=next(inputs.rglob('specialists-input.json')).parent/'reference/2b/overnight'
source=next(inputs.rglob('factorized-input.json')).parent
data=next(inputs.rglob('qwen-nf4')).parent/'data'
sys.path[:0]=[str(root),str(data)]
import score
import submission
from compact_pointer import events,operator
from focus_grounding import stems,proof_score
from calculation_proof import contains_number,published_date
from quantities import dates
from split_by_ids import reader_folds


def read(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False).set_index('qid')


def load(path):
    return json.loads(path.read_text())


def terms(text):
    return sorted(stems(text))


def best(values,k):
    n=min(k,len(values))
    if not n:
        return []
    pick=np.argpartition(-values,n-1)[:n]
    return pick[np.argsort(-values[pick],kind='stable')]


def days_and_dates(text,pub,role):
    day=date.fromisoformat(pub)
    opts={day.toordinal():.62}
    for target,pos,kind in dates(text.lower(),day):
        if kind not in (1,2,3) or abs((target-day).days)>730: continue
        overlap=len(stems(text[max(0,pos-80):pos+90])&role)/max(1,len(role))
        val=.35+.75*overlap
        opts[target.toordinal()]=max(opts.get(target.toordinal(),0.),val)
    return sorted(opts.items(),key=lambda z:-z[1])[:2]


def duration(a,b,op):
    if op=='days': return b-a
    x,y=date.fromordinal(a),date.fromordinal(b)
    months=(y.year-x.year)*12+y.month-x.month-(y.day<x.day)
    return months if op=='months' else months//12


def same(a,b):
    return score.correct(score.norm(a,'number')[0],score.norm(b,'number')[0],'number')


def run():
    train,test=(read(data/f'{s}.csv') for s in ('train','test'))
    questions=pd.concat([train,test])
    base=pd.concat([read(root/f'numeric-archive{s}.csv') for s in ('-oof','')]).loc[questions.index]
    posts=pd.read_parquet(data/'corpus.parquet',columns=['post_id','date','text']).set_index('post_id')
    pids=posts.index.to_numpy()
    stamps=posts.date.astype(str).to_numpy()
    ords=np.asarray([date.fromisoformat(s).toordinal() for s in stamps])
    vocab=TfidfVectorizer(tokenizer=terms,token_pattern=None,lowercase=False,min_df=2,max_features=130000,dtype=np.float32)
    lex=vocab.fit_transform(posts.text)
    em=np.load(next(inputs.rglob('portable-evaluation.json')).parent/'reference/2b/e5-vectors.npy',mmap_mode='r')
    vectors=np.asarray(em[len(questions):],dtype=np.float32)
    assert len(vectors)==len(posts)
    banks=[load(root/'checks'/f'{s}-search-lists.json') for s in ('planned','passage')]
    options=load(root/'checks/numeric-choice-event-candidates.json')
    labels=score.load_gold([str(data/'train.csv')])
    gold={g['id']:g for g in labels}
    programs=load(root/'program-targets-train.json')
    frontier=read(next(inputs.rglob('archive-frontier.csv')))
    groups=read(data/'train_groups.csv').loc[train.index,'group']
    folds=reader_folds(train,groups,source/'kaggle/four-output')
    folds.append((np.arange(len(train)),np.arange(len(train),len(questions))))
    methods=('unrestricted','lag')
    # Every arm evaluates the top 24 unique new publications and at most
    # 3 anchors per side. Labels are accessed only after both arms are built.
    rows={m:{} for m in methods}
    counts={m:defaultdict(Counter) for m in methods}
    for i,r in enumerate(questions.itertuples()):
        op=operator(r.unit)
        if r.answer_format!='number' or not op: continue
        if not re.search('прош|отдел|между|после|перед|до |спустя|раньше|позже|длил|от |с момента|занял',r.question.lower()): continue
        qid=r.Index
        old=[[int(p) for p in base.evidence.iat[i].split()],*[t[qid]['rank'][:24] for t in banks]]
        old_ids=list(dict.fromkeys(p for t in old for p in t))
        existing=options.get(qid,[])
        prev=[base.answer.iat[i],*[o['answer'] for o in existing]]
        lags=[]
        for a in prev:
            try: lag=float(a)
            except ValueError: continue
            if np.isfinite(lag) and 0<lag<=(1500 if op=='days' else 50 if op=='months' else 5) and lag not in lags:
                lags.append(lag)
            if len(lags)==4: break
        if not lags or not old_ids: continue
        mult={'days':1.,'months':30.44,'years':365.25}[op]
        guess=np.array(lags)*mult
        roles=events(r.question)
        roleterms=list(map(stems,roles))
        lexical=(lex@vocab.transform(roles).T).toarray()
        semantic=vectors@np.asarray(em[i],dtype=np.float32)
        old_ix=posts.index.get_indexer(old_ids)
        assert np.all(old_ix>=0)
        cutoff=date.fromisoformat(r.asked_at).toordinal()
        assert np.all(ords[old_ix]<=cutoff)
        rr=np.array([sum(1/(2+t.index(p)) for t in old if p in t) for p in old_ids])
        blocked=(ords>cutoff)
        blocked[old_ix]=True
        entries={m:[] for m in methods}
        for side in (0,1):
            relevance=1.6*lexical[old_ix,side]+.55*semantic[old_ix]+.15*rr
            anchors=old_ix[best(relevance,3)]
            shared_sem=vectors@vectors[anchors].T
            for j,anchor in enumerate(anchors):
                adoc=posts.text.iat[anchor]
                anchor_days=days_and_dates(adoc,stamps[anchor],roleterms[side])
                common=terms(adoc)
                rare=[w for w in common if w in vocab.vocabulary_]
                rare.sort(key=lambda w:-vocab.idf_[vocab.vocabulary_[w]])
                related=(lex@vocab.transform([' '.join(rare[:18])]).T).toarray().ravel()
                basic=1.50*lexical[:,1-side]+.42*semantic+.39*shared_sem[:,j]+.34*related
                for d0,strength in anchor_days:
                    sign=1 if side==0 else -1
                    length=(ords-d0)*sign
                    widths=np.maximum(3.0,.22*guess)+(15 if op!='days' else 0)
                    distance=np.abs(length[:,None]-guess[None,:])/widths
                    tprior=np.exp(-distance).max(axis=1)
                    forbidden=blocked | (length< -35) | (length>1550)
                    for name in methods:
                        scores=basic + (.43*tprior if name=='lag' else 0.)
                        scores[forbidden]=-np.inf
                        for z in best(scores,24):
                            if np.isfinite(scores[z]):
                                entries[name].append((float(scores[z]+.15*strength-.045*j),int(z),int(anchor),side,d0,strength,
                                           float(lexical[z,1-side]),float(related[z]),float(shared_sem[z,j]),float(tprior[z])))
        for name in methods:
            raw=sorted(entries[name],reverse=True)
            selected=list(dict.fromkeys(z for _,z,*_ in raw))[:24]
            pool=set(selected)
            traces={}
            for s,z,anc,side,d0,strength,lexsim,shared,sim,prior in raw:
                if z not in pool: continue
                new_dates=days_and_dates(posts.text.iat[z],stamps[z],roleterms[1-side])
                for d1,quality in new_dates:
                    early,late=(d0,d1) if side==0 else (d1,d0)
                    if early>=late or late>cutoff: continue
                    number=duration(early,late,op)
                    if number<=0: continue
                    pair=(int(pids[anc]),int(pids[z])) if side==0 else (int(pids[z]),int(pids[anc]))
                    key=(number,*pair,early,late)
                    val=s+.10*quality
                    if key not in traces or traces[key][0]<val:
                        traces[key]=(val,[val,lexsim,shared,sim,prior if name=='lag' else 0.,strength,quality,
                                          float(d0==ords[anc]),float(d1==ords[z]),float(side),
                                          float(op=='months'),float(op=='years'),np.log1p(number),min(abs(number-float(v)) for v in lags)/(1+number),
                                          float(any(same(str(number),v) for v in prev)),1/(1+selected.index(z))])
            uniq={}
            for k,(s,f) in sorted(traces.items(),key=lambda item:-item[1][0]):
                number,*_=k
                if number not in uniq:
                    uniq[number]=(k,f)
            picked=list(uniq.values())[:32]
            rows[name][i]=picked
            if qid not in gold: continue
            g=gold[qid]
            goldpairs={frozenset(map(int,t['posts'])) for t in programs.get(qid,[]) if t['op']==op and len(t['posts'])==2}
            goldids=set(g['_G'])
            oldpairs=any(p<=set(old_ids) for p in goldpairs)
            newpairs=any(p<=set(old_ids)|{int(pids[z]) for z in selected} for p in goldpairs)
            archive_hit=any(same(v,g['answer']) for v in prev)
            answer_hit=any(same(str(n),g['answer']) for n in uniq)
            correct_trace=any(same(str(k[0]),g['answer']) and frozenset(k[1:3]) in goldpairs for k in traces)
            tags=['all',r.level]
            if r.level=='heavy' and not archive_hit and frontier.at[qid,'answer_possible'].lower()=='false' and goldpairs:
                def has_calendar(ids):
                    for t in programs.get(qid,[]):
                        if t['op']!=op or len(t['posts'])!=2 or not set(t['posts'])<=ids:
                            continue
                        if all(published_date(arg,{}, {p:dict(date=str(posts.at[p,'date']),text=posts.at[p,'text'])}) for p,arg in zip(t['posts'],t['args'])):
                            return True
                    return False
                packet=dict(format='number',unit=r.unit,question=r.question,date=r.asked_at)
                def literal(p):
                    doc=dict(date=str(posts.at[p,'date']),text=posts.at[p,'text'])
                    return contains_number(g['answer'],r.unit,{p:doc}) and proof_score(g['answer'],packet,[doc])>=.55
                if has_calendar(goldids) and not has_calendar(set(old_ids)&goldids) and not any(literal(p) for p in goldids):
                    tags.append('gold_only_calendar_subset')
            for tag in tags:
                b=counts[name][tag]
                b.update(dict(n=1,selected=len(selected),known_pair=len(goldpairs)>0,old_pair=oldpairs,
                              new_pair=newpairs and not oldpairs,correct_trace=correct_trace,
                              archive_missing=not archive_hit,new_answer=answer_hit and not archive_hit,
                              new_annotated_source=bool(({int(pids[z]) for z in selected}-set(old_ids))&goldids)))
    result={}
    dates_by_id=posts.date.astype(str)
    weights=np.array([g['_w'] for g in labels])
    def utility(i,answer,refs):
        return score.score_item(labels[i],dict(answer=answer,evidence=refs))['s']
    baseline=np.array([utility(i,base.answer.iat[i],base.evidence.iat[i].split()) for i in range(len(train))])
    for name in methods:
        output=base.copy()
        def proposal(i,k):
            n,a,b,*_=k
            return str(n),list(dict.fromkeys([str(a),str(b),*base.evidence.iat[i].split()]))[:5]
        for fit,held in folds:
            xx,yy,ww=[],[],[]
            for i in fit:
                opts=rows[name].get(i,[])
                for k,features in opts:
                    xx.append(features)
                    yy.append(utility(i,*proposal(i,k))-baseline[i])
                    ww.append(weights[i]/len(opts))
            if not xx: continue
            scaler=StandardScaler().fit(xx)
            reg=Ridge(alpha=110).fit(scaler.transform(xx),yy,sample_weight=np.array(ww)/np.mean(ww))
            for i in held:
                opts=rows[name].get(i,[])
                if not opts: continue
                delta=reg.predict(scaler.transform([f for _,f in opts]))
                winner=int(delta.argmax())
                if delta[winner]>.14:
                    ans,refs=proposal(i,opts[winner][0])
                    output.loc[questions.index[i]]=[ans,' '.join(refs)]
        for ids,suffix in ((train.index,'-oof'),(test.index,'')):
            output.loc[ids].to_csv(out/f'lag-{name}{suffix}.csv')
        final=out/f'lag-{name}.csv'
        assert read(final).index.equals(read(data/'sample_submission.csv').index)
        assert not submission.validate_rows(submission.read_csv(final,['qid','answer','evidence'],exact=True),submission.read_csv(data/'test.csv',['qid','answer_format']),set(posts.index))
        assert all(dates_by_id.at[int(p)]<=test.at[i,'asked_at'] for i,r in output.loc[test.index].iterrows() for p in r.evidence.split())
        scored=np.array([utility(i,output.answer.iat[i],output.evidence.iat[i].split()) for i in range(len(train))])
        metrics={}
        for tag,mask in [('all',np.ones(len(train),bool)),('heavy',train.level.eq('heavy').to_numpy()),('heavy_number',((train.level=='heavy')&(train.answer_format=='number')).to_numpy())]:
            w=weights[mask]
            blocks=pd.DataFrame(dict(w=w,d=w*(scored[mask]-baseline[mask]))).groupby(groups.to_numpy()[mask]).sum().to_numpy()
            boot=blocks[np.random.default_rng(42).integers(len(blocks),size=(2000,len(blocks)))].sum(1)
            metrics[tag]=dict(before=100*np.average(baseline[mask],weights=w),after=100*np.average(scored[mask],weights=w),
                              ci=(100*np.quantile(boot[:,1]/boot[:,0],[.025,.975])).tolist())
        result[name]=dict(metrics=metrics,counts=counts[name],changed=[int((output.loc[f.index]!=base.loc[f.index]).any(axis=1).sum()) for f in (train,test)])
    (out/'lag-metrics.json').write_text(json.dumps(result,indent=2))


with threadpool_limits(3):
    run()

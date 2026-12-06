"""Estimate the operation and its two operands on separately held-out stories."""
from collections import defaultdict
from datetime import date
from hashlib import file_digest
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from nto_independent_numeric import CONTENT, DATA, ASSETS, candidates, grade, hit, read, score, submission, reader_folds
from compact_pointer import events

OUT = CONTENT / "operation-reader"
FAMILY = ("published", "date_in_post", "literal", "elapsed", "difference", "sum", "ratio", "other")
TRACE_CLASS = {**{k:1 for k in range(1,6)}, 0:0, 6:2, 7:2, 18:2, 19:2,
               8:3, 9:3, 10:3, 11:4, 12:5, 13:6, 14:6, 15:6}
CUES = tuple(map(re.compile, (
    r"впервые|опубликов|сообщ|написа|публикаци",
    r"произош|состоял|прош[её]л|состоится|открыт",
    r"между|прош[лё]|с момента|со дня|от момента|сколько\s+полных",
    r"на сколько|насколько|разниц|отлич",
    r"сумм|вместе|всего|общ[её]",
    r"во сколько раз|отношен|процент|на сколько %",
    r"план|предполаг|обещ|намеч",
    r"сейчас|последн|к моменту|к дате",
)))
WORD = re.compile(r"[а-яa-z0-9]{3,}",re.I)


def words(s):
    return {m[:5] for m in WORD.findall(s.lower().replace("ё","е"))}


def share(query, w):
    return len(query&w)/max(1,len(query))


def option_value(item, a, docs):
    return score.score_item(item,{"answer":a,"evidence":docs})["s"]


def build(question, refs, docs):
    keys, feat, _ = candidates(question,docs,rich=True,programs=True)
    trace = candidates(question,docs,trace_keys=set(keys),rich=True)
    left,right=map(words,events(question.question))
    whole=words(question.question)
    unit=words(question.unit)
    seen={}
    def context(rank,pos):
        label=(rank,pos)
        if label not in seen:
            txt=docs[rank][0] if rank<len(docs) else question.question
            w=words(txt[max(0,pos-85):pos+120])
            suffix=words(txt[pos:pos+28])
            seen[label]=(w,[share(whole,w),share(left,w),share(right,w),share(unit,suffix)])
        return seen[label]
    key_idx=[]
    families=[]
    features=[]
    actual_refs=[]
    for j,key in enumerate(keys):
        proof=trace.get(key,[])
        if not proof:
            key_idx.append(j)
            families.append(7)
            features.append(np.r_[feat[j], np.zeros(13),[k==7 for k in range(8)]])
            actual_refs.append(())
        for op,a,p,va,b,q,vb in proof:
            family=TRACE_CLASS.get(op,7)
            wa,fa=context(a,p)
            wb,fb=context(b,q)
            features.append(np.r_[feat[j],fa,fb,share(wa,wb),
                                  a==b,1/(1+a),1/(1+b),
                                  (a<len(docs))+(b<len(docs)),
                                  [k==family for k in range(8)]])
            families.append(family)
            actual_refs.append(tuple(dict.fromkeys(refs[k] for k in (a,b) if k<len(refs))))
            key_idx.append(j)
    return keys,np.vstack(features).astype(np.float32),np.array(key_idx),np.array(families),actual_refs,refs


def run():
    OUT.mkdir(exist_ok=True)
    train,test=[read(DATA/f"{p}.csv") for p in ("train","test")]
    questions=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    q=list(questions.itertuples())
    groups=read(DATA/"train_groups.csv").group.loc[train.index]
    posts=pd.read_parquet(DATA/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    dates={p:date.fromisoformat(str(d)) for p,d in posts.date.items()}
    text=posts.text.to_dict()
    ranks=json.loads((CONTENT/"independent-retrieval/ranks.json").read_text())
    reference=json.loads((CONTENT/"independent-retrieval/metrics.json").read_text())["sha256"]
    with (CONTENT/"independent-retrieval/ranks.json").open("rb") as stream:
        assert file_digest(stream,"sha256").hexdigest()==reference
    assert set(ranks)==set(questions.index)
    gold={g["id"]:g for g in score.load_gold([str(DATA/"train.csv")])}
    archive=pd.concat([read(CONTENT/"pool-followup-results"/f"pool-followup{s}.csv") for s in ("-oof","")])
    eligible=[i for i,row in enumerate(q) if row.answer_format in ("number","date")]
    def packet(i, arm):
        ids=ranks[questions.index[i]][arm][:12]
        asked=date.fromisoformat(q[i].asked_at)
        assert all(dates[p]<=asked for p in ids)
        return ids,[(text[p],dates[p]) for p in ids]
    raw={}
    broad={}
    for i in eligible:
        raw[i]=build(q[i],*packet(i,"raw"))
        broad[i]=build(q[i],*packet(i,"expansion"))
    print("NTO_OP_POOLS",len(raw),flush=True)

    def labels(i):
        keys,x,idx,family,proof,refs=raw[i]
        item=gold[questions.index[i]]
        ans=hit(keys,item)[idx]
        sources=set(item["_G"])
        corroboration=np.array([bool(p) and set(p)<=sources for p in proof])
        # Positives with the exact source pair get extra weight. Preserve
        # questions with no candidate so calibration can learn to abstain.
        y=ans.astype(int)
        base=np.where(ans,.55/max(1,ans.sum()),.45/max(1,(~ans).sum()))
        weights=base*np.where(ans&corroboration,2.4,1.)*np.sqrt(item["_w"])
        prior=np.bincount(family,weights=ans*np.where(corroboration,2.,.18),minlength=8)
        return x,y,weights,prior

    labeled={i:labels(i) for i in eligible if i<len(train)}
    question_features=[f"{row.answer_format} {row.unit} {row.question}" for row in q]
    hints=np.array([[bool(pattern.search(row.question.lower())) for pattern in CUES] for row in q],dtype=float)

    def fit_models(fit):
        fit=[i for i in fit if i in labeled]
        model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=85,
                    learning_rate=.055,l2_regularization=3.,random_state=42).fit(
                    np.vstack([labeled[i][0] for i in fit]),np.concatenate([labeled[i][1] for i in fit]),
                    sample_weight=np.concatenate([labeled[i][2] for i in fit])*300)
        writer=TfidfVectorizer(analyzer="char_wb",ngram_range=(3,5),min_df=2,max_features=30000)
        writer.fit([question_features[i] for i in fit])
        from scipy.sparse import hstack
        text_matrix=hstack([writer.transform(question_features),hints],format="csr")
        hist=np.array([labeled[i][3] for i in fit])
        hist/=np.maximum(1.,hist.sum(axis=1,keepdims=True))
        a,b=np.where(hist>0)
        op_model=LogisticRegression(C=1.,max_iter=280,random_state=42).fit(
                 text_matrix[np.array(fit)[a]],b,sample_weight=hist[a,b])
        return model,op_model,text_matrix

    def predict(i,models,pool):
        trace_model,operation_model,text_matrix=models
        keys,x,idx,families,proof,refs=pool[i]
        p=np.clip(trace_model.predict_proba(x)[:,1],.0001,.9999)
        op=np.full(len(FAMILY),.025)
        op[operation_model.classes_]=operation_model.predict_proba(text_matrix[i])[0]
        # Compare trace confidence within each operation. Each operation has
        # one prior, however many candidate pairs it happens to generate.
        logits=np.log(p)-np.log1p(-p)
        hypotheses={}
        for family in set(families):
            ids=np.flatnonzero(families==family)
            best={}
            for pos in ids:
                j=idx[pos]
                if j not in best or logits[pos]>logits[best[j]]:
                    best[j]=pos
            rid=list(best.values())
            mass=softmax(logits[rid]*.9)*op[family]
            for t, pos in enumerate(rid):
                j=idx[pos]
                old,src,lead=hypotheses.get(j,(0.,[],0.))
                hypotheses[j]=(old+mass[t],proof[pos] if mass[t]>lead else src,max(lead,mass[t]))
        j=max(hypotheses,key=lambda j:hypotheses[j][0])
        val,proofs,_=hypotheses[j]
        probs=sorted((z[0] for z in hypotheses.values()),reverse=True)
        margin=probs[0]-(probs[1] if len(probs)>1 else 0.)
        answer=keys[j]
        evidence=[] if answer in ("skip","no_info") else list(dict.fromkeys([*proofs,*refs]))[:5]
        return answer,evidence,float(val),float(margin)

    folds=reader_folds(train,groups,ASSETS/"kaggle/four-output")
    folds.append((np.arange(len(train)),np.arange(len(train),len(questions))))
    variants={a:archive.copy() for a in ("raw","wide","skip","merge")}
    thresholds=((.0,.0),(.22,.06),(.38,.13),(.55,.28),(2.,2.))
    record=[]
    with threadpool_limits(3):
        for fold,(fit,held) in enumerate(folds):
            cv=[]
            for a,b in GroupKFold(2).split(fit,groups=groups.iloc[fit]):
                tweak=fit_models(fit[a])
                cv.append({i:predict(i,tweak,raw) for i in fit[b] if i in raw})
            def evaluate(threshold,skip):
                scores=[]
                for split in cv:
                    total=0.
                    for i,(a,e,p,m) in split.items():
                        k=questions.index[i]
                        item=gold[k]
                        if p<threshold[0] or m<threshold[1]:
                            a,e=("skip",[]) if skip else (archive.at[k,"answer"],archive.at[k,"evidence"].split())
                        val=option_value(item,a,e)
                        if not skip:
                            val-=grade(item,archive.loc[k])["s"]
                        total+=item["_w"]*val
                    scores.append(total)
                return scores
            skip=max(thresholds,key=lambda t:sum(evaluate(t,True)))
            merge=max(thresholds,key=lambda t:sum(evaluate(t,False)) if min(evaluate(t,False))>0 else 0.)
            if min(evaluate(merge,False))<=0:
                merge=(2.,2.)
            model=fit_models(fit)
            for i in held:
                if i not in raw:
                    continue
                qid=questions.index[i]
                a,e,_,_=predict(i,model,raw)
                variants["raw"].loc[qid]=[a," ".join(map(str,e))]
                a,e,p,m=predict(i,model,broad)
                variants["wide"].loc[qid]=[a," ".join(map(str,e))]
                variants["skip"].loc[qid]=[a," ".join(map(str,e))] if p>=skip[0] and m>=skip[1] else ["skip",""]
                if p>=merge[0] and m>=merge[1]:
                    variants["merge"].loc[qid]=[a," ".join(map(str,e))]
            record.append({"fold":fold,"skip":skip,"merge":merge})
            print("NTO_OP_FOLD",fold,skip,merge,flush=True)

    results={}
    for name,pred in variants.items():
        by=defaultdict(list)
        for i in eligible:
            if i>=len(train):
                continue
            key=questions.index[i]
            item=gold[key]
            row=grade(item,pred.loc[key])
            for stratum in ["number_date",item["level"],f"{item['level']}/{item['answer_format']}"]:
                by[stratum].append(row)
        values={stratum:score.summarize(r) for stratum,r in by.items()}
        values["all_formats_composite"]=score.summarize([grade(gold[k],pred.loc[k]) for k in train.index])
        values["test_changes"]=int(pred.loc[test.index].ne(archive.loc[test.index]).any(axis=1).sum())
        for part,frame in [("train",train),("test",test)]:
            p=OUT/f"{name}-{part}.csv"
            pred.loc[frame.index].to_csv(p)
            assert all(dates[int(pid)]<=date.fromisoformat(frame.at[k,"asked_at"])
                       for k,row in pred.loc[frame.index].iterrows() for pid in row.evidence.split())
            wrong=submission.validate_rows(submission.read_csv(p,["qid","answer","evidence"],exact=True),
                        submission.read_csv(DATA/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            assert not wrong
            if part=="test":
                assert pred.loc[frame.index].index.equals(read(DATA/"sample_submission.csv").index)
            with p.open("rb") as f:
                values[part+"_sha256"]=file_digest(f,"sha256").hexdigest()
        results[name]=values
    report={"family":FAMILY,"folds":record,"variants":results}
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_OP_RESULT",json.dumps({k:{r:v[r] for r in ("number_date","all_formats_composite","test_changes","test_sha256")}
                                      for k,v in results.items()}),flush=True)


if __name__=="__main__":
    run()

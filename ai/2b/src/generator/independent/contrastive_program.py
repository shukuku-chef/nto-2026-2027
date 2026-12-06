"""Learn numeric derivations by contrasting operands within a cited publication."""
from collections import defaultdict
from datetime import date
from hashlib import file_digest
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from nto_operation_reader import (
    ASSETS, CONTENT, CUES, DATA, build, grade, hit, read, reader_folds, score, submission,
)

OUT=CONTENT/"contrastive-program"
SEED=3905


def typed_features(row, packet):
    keys,x,idx,family,proof,refs=packet
    hints=np.array([p.search(row.question.lower()) is not None for p in CUES],dtype=np.float32)
    interaction=(np.eye(8,dtype=np.float32)[family,:,None]*hints[None,None,:]).reshape(len(x),-1)
    return keys,np.hstack([x,interaction]),idx,family,proof,refs


def contrasts(packet, item, weights, exact):
    keys,x,idx,kind,proof,refs=packet
    matching=hit(keys,item)[idx]
    gold=set(item["_G"])
    sets=[frozenset(p) for p in proof]
    grounded=np.array([bool(p&gold) for p in sets])
    positive=np.flatnonzero(matching&grounded)
    if not len(positive) and not exact:
        positive=np.flatnonzero(matching)
    if not len(positive):
        return None

    # Compare complete predictions, including the backup citations used in inference.
    merits=np.array([score.score_item(item,{"answer":keys[j],
                     "evidence":list(dict.fromkeys([*proof[i],*refs]))[:5]})["s"]
                     for i,j in enumerate(idx)])
    pos=sorted(positive,key=lambda i:(-merits[i],-x[i,49]))
    representatives={}
    for i in pos:
        representatives.setdefault((int(kind[i]),sets[i]),i)
    chosen=list(representatives.values())[:5]
    pairs=[]
    gaps=[]
    for i in chosen:
        competitors=[]
        for j in np.flatnonzero(merits[i]-merits>1e-8):
            same_source=bool(sets[i]) and sets[i]==sets[j]
            same_op=kind[i]==kind[j]
            affinity=(4*float(same_source)+1.2*float(same_op)
                      +.2*float(bool(sets[i]&sets[j]))+.08*x[j,49])
            competitors.append((affinity,j))
        for _,j in sorted(competitors,key=lambda r:-r[0])[:8]:
            pairs.append(x[i]-x[j])
            gaps.append(merits[i]-merits[j])
    if not pairs:
        return None
    diff=np.asarray(pairs,dtype=np.float32)
    gaps=np.asarray(gaps,dtype=np.float32)
    base=weights*gaps/gaps.sum()
    return diff,base


def train_model(items):
    items=[x for x in items if x is not None]
    diffs=np.vstack([d for d,w in items])
    weight=np.concatenate([w for d,w in items])
    x=np.vstack([diffs,-diffs])
    y=np.r_[np.ones(len(diffs)),np.zeros(len(diffs))]
    model=make_pipeline(StandardScaler(with_mean=False),
                        LogisticRegression(C=.7,fit_intercept=False,max_iter=400,random_state=SEED))
    model.fit(x,y,logisticregression__sample_weight=np.r_[weight,weight]*30)
    return model


def best_choice(model,packet,original):
    keys,x,idx,kind,proof,refs=packet
    confidence=model.decision_function(x)
    best={}
    for i,j in enumerate(idx):
        if j not in best or confidence[i]>confidence[best[j]]:
            best[j]=i
    # Special responses need a separate model of answerability. They cannot
    # compete with traces based only on the relative scores of their operands.
    order=sorted((j for j in best if keys[j] not in score.SPECIAL),key=lambda j:-confidence[best[j]])
    if not order:
        return "skip","",0.,None,keys
    j=order[0]
    row=best[j]
    answer=keys[j]
    fmt=original[1]
    normal,valid=score.norm(original[0],fmt)
    old_scores=[confidence[best[k]] for k in order if valid and score.correct(score.norm(keys[k],fmt)[0],normal,fmt)]
    old=max(old_scores) if old_scores else None
    margin=confidence[row]-(confidence[best[order[1]]] if len(order)>1 else confidence[row]-5)
    delta=confidence[row]-old if old is not None else None
    source=list(dict.fromkeys([*proof[row],*refs]))[:5]
    evidence="" if answer in ("skip","no_info") else " ".join(map(str,source))
    return answer,evidence,float(margin),float(delta) if delta is not None else None,keys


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
    gold={g["id"]:g for g in score.load_gold([str(DATA/"train.csv")])}
    incumbent=pd.concat([read(CONTENT/"pool-followup-results"/f"pool-followup{s}.csv") for s in ("-oof","")])
    eligible=[i for i,row in enumerate(q) if row.answer_format in ("number","date")]
    fit_raw={};fit_gold={};query={};raw_query={}
    for i in eligible:
        k=questions.index[i]
        row=q[i]
        cutoff=date.fromisoformat(row.asked_at)
        def packet(refs):
            assert all(dates[p]<=cutoff for p in refs)
            return typed_features(row,build(row,refs,[(text[p],dates[p]) for p in refs]))
        # Raw independent retrieval is frozen across folds and has no labels.
        raw=ranks[k]["raw"][:10]
        raw_query[i]=packet(raw)
        if i<len(train):
            item=gold[k]
            fit_raw[i]=contrasts(raw_query[i],item,item["_w"]**.5,False)
            # Known proofs inject supervision only into the training view.
            raw_with_gold=list(dict.fromkeys([*raw[:2],*item["_G"][:5],*raw[2:]]))[:12]
            fit_gold[i]=contrasts(packet(raw_with_gold),item,item["_w"]**.5,True)
        query[i]=packet(ranks[k]["expansion"][:12])
    print("NTO_CONTRAST_POOLS",len(query),sum(x is not None for x in fit_raw.values()),
          sum(x is not None for x in fit_gold.values()),flush=True)

    def label_score(k,answer,evidence):
        return score.score_item(gold[k],{"answer":answer,"evidence":evidence.split()})

    gate=[(.30,.8,1.2),(.55,1.3,1.8),(.95,1.8,2.6),(1.5,2.4,3.8)]

    def accept(a,e,m,d,t):
        if not e or a in ("no_info","skip"):
            return False
        return m>=t[2] if d is None else m>=t[0] and d>=t[1]

    folds=reader_folds(train,groups,ASSETS/"kaggle/four-output")
    folds.append((np.arange(len(train)),np.arange(len(train),len(questions))))
    variants={a:incumbent.copy() for a in ("raw","contrasted","merged")}
    audits=[]
    for fold,(fit,held) in enumerate(folds):
        fit=np.asarray([i for i in fit if i in fit_raw])
        held=[i for i in held if i in query]
        # All fitting choices are selected on internal, group-disjoint predictions.
        gains=np.zeros((2,len(gate)))
        for j,(inner,valid) in enumerate(GroupKFold(2).split(fit,groups=groups.iloc[fit])):
            model=train_model(itertools.chain((fit_raw[i] for i in fit[inner]),(fit_gold[i] for i in fit[inner])))
            for i in fit[valid]:
                k=questions.index[i]
                before=incumbent.loc[k]
                a,e,m,d,_=best_choice(model,raw_query[i],(before.answer,q[i].answer_format))
                delta=label_score(k,a,e)["s"]-grade(gold[k],before)["s"]
                gains[j]+=gold[k]["_w"]*delta*np.array([accept(a,e,m,d,t) for t in gate])
        good=[j for j in range(len(gate)) if min(gains[:,j])>0]
        chosen=gate[max(good,key=lambda j:gains[:,j].sum())] if good else None
        a_model=train_model(fit_raw[i] for i in fit)
        b_model=train_model(itertools.chain((fit_raw[i] for i in fit),(fit_gold[i] for i in fit)))
        for i in held:
            k=questions.index[i]
            raw=incumbent.at[k,"answer"]
            for name,model in [("raw",a_model),("contrasted",b_model)]:
                a,e,m,d,_=best_choice(model,query[i],(raw,q[i].answer_format))
                variants[name].loc[k]=[a,e]
            if chosen is not None:
                a,e,m,d,_=best_choice(b_model,raw_query[i],(raw,q[i].answer_format))
                if accept(a,e,m,d,chosen):
                    variants["merged"].loc[k]=[a,e]
        audits.append(dict(fold=fold,fit=len(fit),held=len(held),threshold=chosen,gains=gains.tolist()))
        print("NTO_CONTRAST_FOLD",fold,chosen,flush=True)

    reference=[grade(gold[k],incumbent.loc[k]) for k in train.index]
    report={"baseline":score.total(reference),"folds":audits,"variants":{}}
    for name,pred in variants.items():
        by=defaultdict(list)
        for k in train.index:
            r=grade(gold[k],pred.loc[k])
            by["all"].append(r)
            if gold[k]["answer_format"] in ("date","number"):
                by["numeric"].append(r)
                by[f"{gold[k]['level']}/{gold[k]['answer_format']}"].append(r)
        record={"score":{tag:score.total(items) for tag,items in by.items()},
                "score_unclipped":{tag:100*sum(r["s"]*r["w"] for r in items)/sum(r["w"] for r in items)
                                   for tag,items in by.items()},"files":{}}
        for part,frame in [("train",train),("test",test)]:
            p=OUT/f"{name}-{part}.csv"
            pred.loc[frame.index].to_csv(p)
            assert all(dates[int(x)]<=date.fromisoformat(frame.at[k,"asked_at"])
                       for k,row in pred.loc[frame.index].iterrows() for x in row.evidence.split())
            wrong=submission.validate_rows(submission.read_csv(p,["qid","answer","evidence"],exact=True),
                        submission.read_csv(DATA/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            assert not wrong
            if part=="test":
                assert pred.loc[frame.index].index.equals(read(DATA/"sample_submission.csv").index)
            with p.open("rb") as stream:
                record["files"][part]={"rows":len(frame),"sha256":file_digest(stream,"sha256").hexdigest(),
                    "changes":int(pred.loc[frame.index].ne(incumbent.loc[frame.index]).any(axis=1).sum())}
        report["variants"][name]=record
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_CONTRAST_RESULT",json.dumps({k:v["score"] for k,v in report["variants"].items()}),flush=True)


if __name__=="__main__":
    with threadpool_limits(3):
        run()

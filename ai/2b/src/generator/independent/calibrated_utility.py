"""Estimate the official score components for existing answer proposals."""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


INPUT=Path("/kaggle/input")
OUT=Path("/kaggle/working")/"calibrated-utility-by-format"
FORMATS=("number","date","yesno","status","choice")
SEED=9081
WORDS=re.compile(r"[а-яa-z0-9]{2,}")
PLACEHOLDER=re.compile(r"\[(?:имя|ник|ссылка|адрес|телефон)\]")


def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def both(folder,name):
    return pd.concat([read(folder/f"{name}{s}.csv") for s in ("-oof","")])


def response(answer,evidence):
    return dict(answer=answer,evidence=list(dict.fromkeys(map(int,evidence)))[:5])


def match(a,b,fmt,score):
    x,u=score.norm(a,fmt)
    y,v=score.norm(b,fmt)
    return u and v and score.correct(x,y,fmt)


def program_inputs():
    specs=(
        ("calendar-clock-audit","candidates.json","wider","candidate_sha256"),
        ("extractive-operands","candidates.json","expanded","candidates_sha256"),
        ("extractive-prospective-dates","candidates.json","expanded","candidates_sha256"),
        ("extractive-comparison-body","candidates.json","expanded","candidates_sha256"),
    )
    sources=[]
    for folder,filename,arm,check in specs:
        path=next(p for p in INPUT.rglob(filename) if p.parent.name==folder)
        digest=json.loads(path.with_name("metrics.json").read_text())[check]
        assert sha256(path.read_bytes()).hexdigest()==digest
        rows=json.loads(path.read_bytes())
        sources.append({k:[(str(a),list(map(int,refs))) for a,_,refs in v[arm][:18]] for k,v in rows.items()})

    bank=next(INPUT.rglob("program-bank-input.json")).with_name("numeric-choice-event-candidates.json")
    assert sha256(bank.read_bytes()).hexdigest()=="6c0c98dddff74047882d1822f2ba691cb0b84752e4b3238f59f9fe66404be4ec"
    numeric=json.loads(bank.read_bytes())
    sources.append({k:[(str(r["answer"]),list(map(int,[*r["evidence"],*(r.get("pair") or [])])))
                       for r in rows[:18]] for k,rows in numeric.items()})
    return sources


def status_inputs():
    sources=[]
    for folder,modes in (
        ("status-update-adjacent",("adjacent","adjacent_pair")),
        ("extractive-status-spans",("raw","expanded")),
    ):
        path=next(p for p in INPUT.rglob("candidates.json") if p.parent.name==folder)
        digest=json.loads(path.with_name("metrics.json").read_text())["candidates_sha256"]
        assert sha256(path.read_bytes()).hexdigest()==digest
        rows=json.loads(path.read_bytes())
        for mode in modes:
            if folder=="status-update-adjacent":
                sources.append({k:[(a,refs[:2]) for _,a,refs in v[mode]] for k,v in rows.items()})
            else:
                sources.append({k:[(a,refs[:1]) for a,_,refs in v[mode]] for k,v in rows.items()})
    return sources


def numeric_pair_inputs():
    specs=(
        ("calendar-clock-audit","wider","candidate_sha256"),
        ("extractive-operands","expanded","candidates_sha256"),
        ("reciprocal-calendar","bridge","sha256"),
    )
    sources=[]
    for folder,mode,check in specs:
        path=next(p for p in INPUT.rglob("candidates.json") if p.parent.name==folder)
        digest=json.loads(path.with_name("metrics.json").read_text())[check]
        assert sha256(path.read_bytes()).hexdigest()==(digest["candidates"] if isinstance(digest,dict) else digest)
        rows=json.loads(path.read_bytes())
        sources.append({k:[(str(a[0]),list(map(int,a[-1]))) for a in v[mode][:24] if len(set(a[-1]))==2]
                        for k,v in rows.items()})

    bank=next(INPUT.rglob("program-bank-input.json")).with_name("numeric-choice-event-candidates.json")
    assert sha256(bank.read_bytes()).hexdigest()=="6c0c98dddff74047882d1822f2ba691cb0b84752e4b3238f59f9fe66404be4ec"
    numeric=json.loads(bank.read_bytes())
    sources.append({k:[(str(r["answer"]),list(map(int,r["pair"]))) for r in rows if len(set(r.get("pair") or []))==2][:24]
                    for k,rows in numeric.items()})
    return sources


def source_clusters(ids, signature):
    representatives={}
    heads={}
    for pid in dict.fromkeys(ids):
        body=signature(pid)
        representative=pid
        for earlier,known in heads.items():
            matches=len(body&known)
            if matches>=8 and matches>=.60*min(len(body),len(known)):
                representative=earlier
                break
        if representative==pid:
            heads[pid]=body
        representatives[pid]=representative
    return representatives


def confidence_features(row,old,variants,raw,learned,dates,score,program=None,expand=False,
                        logits=None,pairs=False,signature=None):
    labels=[a for a,_ in variants]
    supports=[set(refs) for _,refs in variants]
    current=old["answer"]
    sources=old["evidence"]
    first={p:i for i,p in enumerate(raw)}
    second={p:i for i,p in enumerate(learned)}
    q=Counter(labels)
    formats=[row.answer_format==s for s in FORMATS]
    all_pairs=defaultdict(set)
    if pairs:
        for entries in program:
            for value,proof in entries:
                form,valid=score.norm(value,row.answer_format)
                if valid and isinstance(form,float) and np.isfinite(form) and len(set(proof))==2:
                    all_pairs[tuple(sorted(proof))].add(form)

    def paired_support(answer):
        hits=defaultdict(dict)
        for family,entries in enumerate(program):
            for rank,(value,docs) in enumerate(entries):
                if len(set(docs))!=2 or not match(value,answer,row.answer_format,score):
                    continue
                identity=tuple(sorted(docs))
                hits[identity].setdefault(family,1/(3+rank))
        return hits

    def pair_quality(pair,votes):
        a,b=pair
        n=len(set(pair)&set(sources))
        retrieval=min(max(1/(1+first.get(p,90)),1/(1+second.get(p,90))) for p in (a,b))
        return sum(votes.values())+.18*n+.30*retrieval-.028*np.log1p(len(all_pairs.get(pair,())))

    options=[old]
    seen={current}
    for label,_ in q.most_common():
        if label in seen or label=="skip" or len(options)>=7:
            continue
        seen.add(label)
        if not score.norm(label,row.answer_format)[1]:
            continue
        votes=defaultdict(float)
        for value,refs in variants:
            if match(value,label,row.answer_format,score):
                for i,p in enumerate(refs):
                    votes[p]+=1/(1+i)
        order=sorted(votes,key=lambda p:(-votes[p],first.get(p,90),p))
        options.append(response(label,[] if label=="no_info" else [*order,*sources,*raw]))
    if program and expand:
        votes=defaultdict(float)
        proofs=defaultdict(Counter)
        for entries in program:
            local=set()
            for rank,(answer,proof) in enumerate(entries):
                normal,valid=score.norm(answer,row.answer_format)
                if not valid or (row.answer_format=="number" and
                                 (not isinstance(normal,float) or not np.isfinite(normal))):
                    continue
                label=str(normal)
                if label not in local:
                    votes[label]+=1/(3+rank)
                    local.add(label)
                for position,p in enumerate(dict.fromkeys(proof)):
                    proofs[label][p]+=1/((3+rank)*(1+position))
        for label in sorted(votes,key=lambda v:-votes[v]):
            order=sorted(proofs[label],key=lambda p:(-proofs[label][p],first.get(p,90),p))
            if pairs:
                hits=paired_support(label)
                if hits:
                    pair=max(hits,key=lambda p:pair_quality(p,hits[p]))
                    order=sorted(pair,key=lambda p:(first.get(p,90),p))
            candidate=response(label,[*order,*sources,*raw])
            matching=[opt for opt in options if match(opt["answer"],label,row.answer_format,score)]
            if matching and (not (pairs or logits is not None)
                             or any(opt["evidence"]==candidate["evidence"] for opt in matching)):
                continue
            options.append(candidate)
            if len(options)>=12:
                break
    if current!="skip":
        options.append(response("skip",[]))

    clusters=None
    if signature:
        scope=[*sources,*(p for _,refs in variants for p in refs),*(p for opt in options for p in opt["evidence"])]
        clusters=source_clusters(scope,signature)

    def features(offer):
        a=offer["answer"]
        refs=offer["evidence"]
        same=[match(x,a,row.answer_format,score) for x in labels]
        kind=score.norm(a,row.answer_format)[0]
        finite=bool(isinstance(kind,float) and np.isfinite(kind))
        age=[(dates[row.asked_at]-dates[p]).days for p in refs]
        support_refs=[len(set(refs)&s) for s in supports]
        weighted=[float(z) for z,v in zip(support_refs,same) if v]
        shared=sum(p in first and p in second for p in refs)
        witness=[]
        if program is not None:
            for entries in program:
                matches=[(j,proof) for j,(value,proof) in enumerate(entries)
                         if match(value,a,row.answer_format,score)]
                witness.extend((1/(1+matches[0][0]) if matches else 0.,
                                max((len(set(refs)&set(proof)) for _,proof in matches),default=0),
                                min(len(matches),4)/4))
        confidence=[]
        if logits is not None:
            value=logits.get(a,-30.)
            confidence=[a in logits,value,value-logits.get(current,-30.),sum(other>value for other in logits.values())]
        pair_features=[]
        if pairs:
            hits=paired_support(a)
            if hits:
                pair=max(hits,key=lambda p:pair_quality(p,hits[p]))
                pair_features=[pair_quality(pair,hits[pair]),len(hits),len(hits[pair]),len(all_pairs.get(pair,())),
                               len(set(pair)&set(sources)),len(set(pair)&set(refs)),
                               max(len(h) for h in hits.values()),max(len(set(p)&set(sources)) for p in hits)]
            else:
                pair_features=[0.]*8
        source_agreement=[]
        if clusters is not None:
            cited={clusters[p] for p in refs}
            support=set()
            competing=set()
            for matched,proof in zip(same,supports,strict=True):
                bucket=support if matched else competing
                bucket.update(clusters[p] for p in proof)
            original={clusters[p] for p in sources}
            uncontested=support-competing
            source_agreement=[len(cited),len(refs)-len(cited),len(support),len(competing),
                              len(uncontested),len(support&competing),len(cited&uncontested),
                              len(cited&original),len(cited-original)]
        return [*formats,a==current,a=="skip",a=="no_info",a=="promised",finite,
                np.log1p(abs(kind)) if finite else 0.,len(refs),len(labels),len(q),q.most_common(1)[0][1],
                sum(same),sum(same)/max(1,len(labels)),sum(match(t,current,row.answer_format,score) for t in labels),
                len(set(refs)&set(sources)),shared,np.log1p(min(age,default=950)),np.log1p(max(age,default=950)),
                max((1/(1+first[p]) for p in refs if p in first),default=0.),
                max((1/(1+second[p]) for p in refs if p in second),default=0.),
                np.mean([first.get(p,72)/72 for p in refs]) if refs else 1.,
                np.mean([second.get(p,72)/72 for p in refs]) if refs else 1.,
                max(weighted,default=0.),np.mean(weighted) if weighted else 0.,
                *same,*support_refs,*witness,*confidence,*pair_features,*source_agreement]
    return options,np.asarray([features(p) for p in options],dtype=np.float32)


def fit_models(qids,packets,labels,score):
    rows=[]
    values=[]
    weights=[]
    for qid in qids:
        opts,x=packets[qid]
        item=labels[qid]
        for a,data in zip(opts,x):
            if a["answer"]=="skip":
                continue
            m=score.score_item(item,a)
            values.append([m["a"]>0,m["a"]==1,m["e"]])
            rows.append(data)
            weights.append(np.sqrt(item["_w"])/len(opts))
    y=np.asarray(values)
    x=np.asarray(rows)
    weights=np.asarray(weights)
    models=[]
    for z in range(2):
        estimator=make_pipeline(StandardScaler(),LogisticRegression(C=.13,max_iter=400,random_state=SEED))
        estimator.fit(x,y[:,z],logisticregression__sample_weight=weights*4)
        models.append(estimator)
    relevance=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=15,min_samples_leaf=30,
                learning_rate=.055,l2_regularization=1.8,random_state=SEED)
    relevance.fit(x,y[:,2],sample_weight=weights*4)
    return (*models,relevance)


def utility(packet,models):
    variants,x=packet
    correct,grounded,ap=models
    ok=correct.predict_proba(x)[:,1]
    full=np.minimum(ok,grounded.predict_proba(x)[:,1])
    relevance=np.clip(ap.predict(x),0,1)
    guess=.7*(-.5+ok+.5*full)+.3*relevance
    for j,p in enumerate(variants):
        if p["answer"]=="skip":
            guess[j]=-.175
    return guess


def main(use_programs=False,expand=False,status=False,pairs=False,source_agreement=False):
    global OUT
    if status:
        OUT=OUT.with_name("utility-status-witnesses" if expand else "utility-status-check")
    elif pairs:
        OUT=OUT.with_name("utility-numeric-pairs")
    elif use_programs:
        OUT=OUT.with_name("utility-typed-witnesses" if expand else "utility-typed-check")
    elif source_agreement:
        OUT=OUT.with_name("utility-syndication")
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    variants=next(INPUT.rglob("factorized-input.json")).parent/"alternatives"
    enhanced=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    sys.path[:0]=[str(data),str(next(INPUT.rglob("split_by_ids.py")).parent)]
    import score
    import submission
    from split_by_ids import reader_folds
    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    qs=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    groups=read(data/"train_groups.csv").group.loc[train.index]
    labels={i["id"]:i for i in score.load_gold([str(data/"train.csv")])}
    base=both(story,"pool-followup").loc[qs.index]
    names=sorted(p.name.removesuffix("-oof.csv") for p in variants.glob("*-oof.csv")
                 if (variants/(p.name.removesuffix("-oof.csv")+".csv")).exists())
    inputs=[both(variants,name).reindex(qs.index).fillna("") for name in names]
    assert len(inputs)>=8
    raw=json.loads((story/"independent-story-ranks.json").read_text())
    new=json.loads(enhanced.read_text())
    target_sha=json.loads(enhanced.with_name("metrics.json").read_text())["sha256"]
    assert sha256(enhanced.read_bytes()).hexdigest()==target_sha
    columns=["post_id","date","text"] if source_agreement else ["post_id","date"]
    posts=pd.read_parquet(data/"corpus.parquet",columns=columns).set_index("post_id")
    tim={p:pd.Timestamp(d) for p,d in posts.date.items()}
    tim.update({d:pd.Timestamp(d) for d in set(qs.asked_at)})
    active_formats=("status",) if status else ("number",) if pairs else ("date","number") if use_programs else FORMATS
    program=status_inputs() if status else numeric_pair_inputs() if pairs else program_inputs() if use_programs else None
    reader_scores=None
    if status:
        path=next(INPUT.rglob("complete-answer-scores.json"))
        assert sha256(path.read_bytes()).hexdigest()=="16ca2abf8b6bc37a1c305014d21ffd4f98e07b0ca047c3ff1df23f8f826414d8"
        reader_scores=json.loads(path.read_bytes())
    signature=None
    if source_agreement:
        @lru_cache(maxsize=18000)
        def signature(pid):
            text=posts.at[pid,"text"].lower().replace("ё","е")
            words=WORDS.findall(PLACEHOLDER.sub(" ",text))
            return frozenset(zip(words,words[1:],words[2:]))

    packets={}
    for row in qs.itertuples():
        qid=row.Index
        latest=tim[row.asked_at]
        r=base.loc[qid]
        prior=response(r.answer,r.evidence.split())
        pool=[]
        for model in inputs:
            pred=model.loc[qid]
            ans=pred.answer if submission.valid_answer(pred.answer,row.answer_format) else "skip"
            refs=[int(p) for p in pred.evidence.split() if tim[int(p)]<=latest]
            pool.append((ans,refs))
        a=raw[qid]["expansion"][:48]
        b=new[qid]["adapted"][:48]
        assert all(tim[p]<=latest for p in set(a)|set(b)|set(prior["evidence"]))
        witnesses=None
        if program is not None:
            witnesses=[[(answer,[p for p in proof if tim[p]<=latest])
                        for answer,proof in family.get(qid,[])]
                       if row.answer_format in active_formats else [] for family in program]
        logits=None
        if reader_scores is not None:
            logits={}
            if row.answer_format=="status":
                values=reader_scores[qid]
                best=max(values["logits"])
                logits={a:float(np.clip(z-best,-30,0)) for a,z in zip(values["options"],values["logits"],strict=True)}
        packets[qid]=confidence_features(row,prior,pool,a,b,tim,score,witnesses,expand,logits,pairs,signature)
    print("NTO_UTILITY_READY",len(packets),len(inputs),flush=True)

    baseline={qid:score.score_item(item,packets[qid][0][0]) for qid,item in labels.items()}
    gates=[(threshold,limit) for threshold in (.025,.055,.09,.13,.18) for limit in ("all","answer","skip")]
    folds=reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(qs))))
    outputs={name:base.copy() for name in ("direct","guarded","by_format")}
    settings=[]
    format_settings=[]
    for fold,(fit,held) in enumerate(folds):
        ids=train.index[fit]
        inner=[]
        for ia,ib in GroupKFold(3).split(ids,groups=groups.loc[ids]):
            models=fit_models(ids[ia],packets,labels,score)
            gains=Counter()
            for qid in ids[ib]:
                if qs.at[qid,"answer_format"] not in active_formats:
                    continue
                opts,_=packets[qid]
                est=utility(packets[qid],models)
                choice=int(np.argmax(est))
                if choice==0:
                    continue
                action="skip" if opts[choice]["answer"]=="skip" else "answer"
                item=labels[qid]
                gain=item["_w"]*(score.score_item(item,opts[choice])["s"]-baseline[qid]["s"])
                for margin,mode in gates:
                    if (mode=="all" or mode==action) and est[choice]-est[0]>=margin:
                        gains[margin,mode]+=gain
                        gains[item["answer_format"],margin,mode]+=gain
            inner.append(gains)
        possible=[g for g in gates if min(x[g] for x in inner)>=0 and sum(x[g] for x in inner)>0]
        selected=max(possible,key=lambda g:sum(x[g] for x in inner)) if possible else None
        by_format={}
        for fmt in FORMATS:
            safe=[g for g in gates if min(x[fmt,*g] for x in inner)>=0
                  and sum(x[fmt,*g]>0 for x in inner)>=2]
            if safe:
                by_format[fmt]=max(safe,key=lambda g:sum(x[fmt,*g] for x in inner))
        fitted=fit_models(ids,packets,labels,score)
        for qid in qs.index[held]:
            if qs.at[qid,"answer_format"] not in active_formats:
                continue
            opts,_=packets[qid]
            est=utility(packets[qid],fitted)
            top=int(np.argmax(est))
            if top==0:
                continue
            chosen=opts[top]
            change=chosen["answer"]," ".join(map(str,chosen["evidence"]))
            outputs["direct"].loc[qid]=change
            mode="skip" if chosen["answer"]=="skip" else "answer"
            if selected and (selected[1]=="all" or selected[1]==mode) and est[top]-est[0]>=selected[0]:
                outputs["guarded"].loc[qid]=change
            rule=by_format.get(qs.at[qid,"answer_format"])
            if rule and (rule[1]=="all" or rule[1]==mode) and est[top]-est[0]>=rule[0]:
                outputs["by_format"].loc[qid]=change
        settings.append(selected)
        format_settings.append(by_format)
        print("NTO_UTILITY_FOLD",fold,selected,by_format,flush=True)

    old=[baseline[k] for k in train.index]
    out={"settings":settings,"format_settings":format_settings,"rows":len(packets),
         "program_families":len(program) if program else 0,"expand":expand,"active_formats":active_formats,
         "baseline":score.summarize(old),"variants":{},"retrieval_sha256":target_sha}
    if source_agreement:
        out["duplicate_rows"]={part:sum(bool(packets[k][1][0,-8]>0) for k in subset.index)
                               for part,subset in (("train",train),("test",test))}
    for name,pred in outputs.items():
        after=[score.score_item(labels[k],response(pred.at[k,"answer"],pred.at[k,"evidence"].split())) for k in train.index]
        paired=defaultdict(lambda:np.zeros(2))
        for a,b in zip(old,after,strict=True):
            paired[groups.at[a["qid"]]]+=a["w"]*np.array([b["s"]-a["s"],1.])
        blocks=np.asarray(list(paired.values()))
        sampled=blocks[np.random.default_rng(SEED).integers(0,len(blocks),(2500,len(blocks)))].sum(1)
        result={"score":score.summarize(after),"paired_ci":np.quantile(100*sampled[:,0]/sampled[:,1],[.025,.975]).tolist(),"files":{}}
        for part,frame in (("train",train),("test",test)):
            chunk=pred.loc[frame.index]
            file=OUT/f"{name}-{part}.csv"
            chunk.to_csv(file)
            assert all(tim[int(p)]<=tim[frame.at[k,"asked_at"]] for k,row in chunk.iterrows() for p in row.evidence.split())
            assert not submission.validate_rows(submission.read_csv(file,["qid","answer","evidence"],exact=True),
                    submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            if part=="test":
                assert chunk.index.equals(read(data/"sample_submission.csv").index)
            result["files"][part]=dict(changes=int(chunk.ne(base.loc[frame.index]).any(axis=1).sum()),sha256=sha256(file.read_bytes()).hexdigest())
        out["variants"][name]=result
    (OUT/"metrics.json").write_text(json.dumps(out,indent=2))
    print("NTO_UTILITY_SCORE",{k:v["score"]["S"] for k,v in out["variants"].items()},flush=True)


if __name__=="__main__":
    with threadpool_limits(3):
        main()

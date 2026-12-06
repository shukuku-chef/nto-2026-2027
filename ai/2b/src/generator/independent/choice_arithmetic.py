"""Check whether number choices can be derived from dated publications."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from shared_quantity_units import NUMBER, collect, measure, raw_number, read, request, terms


INPUT=Path("/kaggle/input")
OUT=Path("/kaggle/working/choice-arithmetic")
SEED=8081
ANSWERS="abcd"
OPTION_LABEL=re.compile(r"^\s*[abcdабвг]\s*[:.)]\s*",re.I)
RATIO_SUFFIX=re.compile(r"^\s+(?:раз(?:а)?|кратн\w*)\s*[.!]?$")
FRAGMENT=re.compile(r"(?<!\w)[а-яё₽%]+",re.I)
PUNCTUATION=re.compile(r"[ .,!)]*")
UNIT_NAMES={"rub_m2":"рублей за м²","rub":"рублей","people":"человек","volume":"м³","area":"м²",
            "points":"баллов","medals":"медалей","fraction":"процентов","tonnes":"тонн","quantity":"объектов"}


def numeric_options(options,question):
    values=[]
    families=set()
    templates=set()
    for option in options:
        text=OPTION_LABEL.sub("",option.lower().replace("ё","е")).strip()
        mentions=list(NUMBER.finditer(text))
        if len(mentions)!=1:
            return None
        match=mentions[0]
        tail=text[match.end():]
        scale,family,end=measure(tail)
        ratio=bool(RATIO_SUFFIX.fullmatch(tail))
        trailer="" if ratio or PUNCTUATION.fullmatch(tail[end:]) else " ".join(FRAGMENT.findall(tail[end:]))
        if not trailer and not ratio and not PUNCTUATION.fullmatch(tail[end:]):
            return None
        templates.add((" ".join(FRAGMENT.findall(text[:match.start()])),trailer))
        if len(templates)>1:
            return None
        amount=raw_number(match)
        if not math.isfinite(amount) or abs(amount)>1e13:
            return None
        values.append((amount,scale,bool(end or ratio)))
        if family:
            families.add(family)
    if len(families)>1:
        return None
    found=[]
    for part in FRAGMENT.finditer(question):
        scale,family,_=measure(question[part.start():])
        if family:
            found.append((scale,family))
    requested_family=next(iter(families)) if families else next((fam for _,fam in found),None)
    requested_scale=next((scale for scale,fam in found if fam==requested_family),1.)
    normalized=[n*(scale if explicit else requested_scale) for n,scale,explicit in values]
    if len(set(normalized))!=4:
        return None
    return normalized,UNIT_NAMES.get(requested_family,""),requested_family


def literal(question,family,documents,posts):
    topic=terms(question)
    offered=[]
    for rank,p in enumerate(documents):
        body=posts.at[p,"text"].lower().replace("ё","е")
        for m in NUMBER.finditer(body):
            value=raw_number(m)
            if not math.isfinite(value) or abs(value)>1e13:
                continue
            scale,actual,end=measure(body[m.end():m.end()+60])
            if family is not None and actual!=family:
                continue
            slice_=body[max(0,m.start()-105):m.end()+end+85]
            nearby=len(terms(slice_)&topic)/max(1,len(topic))
            if nearby<.16:
                continue
            offered.append((value*scale,.72*nearby+.14/(1+rank)+.12*bool(actual),p))
    return offered


def choose(choices,inputs,score):
    found=defaultdict(dict)
    for candidate,strength,p in inputs:
        for j,value in enumerate(choices):
            if score.correct(float(candidate),float(value),"number"):
                found[j][int(p)]=max(strength,found[j].get(int(p),0.))
    ranking=[]
    for j,sources in found.items():
        order=sorted(sources,key=lambda p:(-sources[p],p))
        strength=sources[order[0]]+.08*sum(sources[p] for p in order[1:3])
        ranking.append((ANSWERS[j],strength,order[:5]))
    return sorted(ranking,key=lambda x:(-x[1],x[0]))


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    sys.path[:0]=[str(data),str(next(INPUT.rglob("split_by_ids.py")).parent)]
    from split_by_ids import reader_folds
    import score
    import submission

    path=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="trained-background-merge")
    blob=path.read_bytes()
    digest=sha256(blob).hexdigest()
    assert digest==json.loads(path.with_name("metrics.json").read_bytes())["sha256"]["ranks"]
    ranked=json.loads(blob)
    fixed_path=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    fixed_blob=fixed_path.read_bytes()
    fixed_hash=sha256(fixed_blob).hexdigest()
    assert fixed_hash==json.loads(fixed_path.with_name("metrics.json").read_bytes())["sha256"]
    fixed=json.loads(fixed_blob)
    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    groups=read(data/"train_groups.csv").group.loc[train.index]
    qs=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    base=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    times=posts.date.astype(str).to_dict()
    gold={r["id"]:r for r in score.load_gold([str(data/"train.csv")])}
    candidates={}
    calibration={}
    requested={}
    for row in qs.itertuples():
        if row.answer_format!="choice":
            continue
        k=row.Index
        question=row.question.lower().replace("ё","е")
        option=numeric_options(json.loads(row.options),question)
        if not option:
            continue
        values,unit,family=option
        ids=ranked[k]["background"][:16]
        assert all(times[p]<=row.asked_at for p in ids)
        literals=literal(question,family,ids,posts)
        op,_=request(question,unit)
        requested[k]=op
        calculated=[]
        if op:
            prepared=SimpleNamespace(question=question,unit=unit,asked_at=row.asked_at)
            calculated=[(float(a),strength,p) for a,strength,p,_ in collect(prepared,ids,posts,times,True)]
            if k in gold:
                frozen=fixed[k]["dense"][:16]
                native=collect(prepared,frozen,posts,times,True)
                calibration[k]=choose(values,[(float(a),strength,p) for a,strength,p,_ in native],score)
        prior=choose(values,literals,score)
        by_operation=choose(values,calculated,score)
        candidates[k]={"literal":prior,"arithmetic":by_operation,"combined":by_operation if by_operation else prior}
    print("NTO_CHOICE_ARITHMETIC_READY",len(candidates),Counter(requested.values()),flush=True)

    def pick(k,option):
        if not option:
            return None
        answer,_,refs=option[0]
        before=list(map(int,base.at[k,"evidence"].split()))
        return dict(answer=answer,evidence=list(dict.fromkeys([*refs,*before]))[:5])

    def scored(k,guess):
        return score.score_item(gold[k],guess)

    origin={k:dict(answer=r.answer,evidence=list(map(int,r.evidence.split()))) for k,r in base.iterrows()}
    before={k:scored(k,origin[k]) for k in train.index}
    outputs={m:base.copy() for m in ("literal","combined","guarded")}
    folds=reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(qs))))
    grid=((.34,.10),(.45,.14),(.56,.19),(.70,.23))
    selected=[]

    def qualify(group,option):
        return bool(option and option[0][1]>=group[0] and (len(option)==1 or option[0][1]-option[1][1]>=group[1]))

    for fold,(fit,held) in enumerate(folds):
        keys=train.index[fit].intersection(candidates)
        splits=[]
        subsets=GroupKFold(2).split(keys,groups=groups.loc[keys]) if groups.loc[keys].nunique()>=2 else ()
        for _,valid in subsets:
            improvement=Counter()
            for loc in valid:
                k=keys[loc]
                # Tune only on calculations from a frozen search, not adaptive fold outputs.
                choices=calibration.get(k,[])
                if not choices:
                    continue
                produced=pick(k,choices)
                delta=gold[k]["_w"]*(scored(k,produced)["s"]-before[k]["s"])
                for rule in grid:
                    if qualify(rule,choices):
                        improvement[rule]+=delta
            splits.append(improvement)
        good=[rule for rule in grid if len(splits)==2 and min(g[rule] for g in splits)>0]
        limit=max(good,key=lambda r:sum(g[r] for g in splits)) if good else None
        selected.append(limit)
        for k in qs.index[held].intersection(candidates):
            for name in ("literal","combined","guarded"):
                found=candidates[k][name if name!="guarded" else "arithmetic"]
                if name=="guarded" and (not limit or not qualify(limit,found)):
                    continue
                pred=pick(k,found)
                if pred:
                    outputs[name].loc[k]=pred["answer"]," ".join(map(str,pred["evidence"]))
        print("NTO_CHOICE_ARITHMETIC_FOLD",fold,len(keys),limit,flush=True)

    scope=train.index.intersection(candidates)
    summary=dict(archive=score.total(before.values()),scope=score.total([before[k] for k in scope]) if len(scope) else None,
                 sizes={"train":len(scope),"test":len(test.index.intersection(candidates)),
                        "operations":sum(requested[k] is not None for k in scope)},selected=selected,
                 retrieval_sha256=digest,calibration_sha256=fixed_hash,arms={})
    for name,pred in outputs.items():
        files={}
        for part,frame in (("train",train),("test",test)):
            path=OUT/f"{name}-{part}.csv"
            out=pred.loc[frame.index]
            out.to_csv(path)
            assert all(times[int(p)]<=frame.at[k,"asked_at"] for k,r in out.iterrows() for p in r.evidence.split())
            assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                                                submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            if part=="test":
                assert out.index.equals(read(data/"sample_submission.csv").index)
            files[part]=dict(changes=int(out.ne(base.loc[frame.index]).any(axis=1).sum()),sha256=sha256(path.read_bytes()).hexdigest())
        after={k:scored(k,dict(answer=pred.at[k,"answer"],evidence=pred.at[k,"evidence"].split())) for k in train.index}
        blocks=defaultdict(lambda:np.zeros(2))
        for k,r in before.items():
            blocks[groups[k]]+=r["w"]*np.array([after[k]["s"]-r["s"],1.])
        b=np.array(list(blocks.values()))
        sample=b[np.random.default_rng(SEED).integers(len(b),size=(1200,len(b)))].sum(1)
        summary["arms"][name]=dict(S=score.total(after.values()),scope=score.total([after[k] for k in scope]) if len(scope) else None,
                                   CI=np.quantile(100*sample[:,0]/sample[:,1],[.025,.975]).tolist(),files=files)
    saved=json.dumps({k:[dict(answer=a,evidence=refs,support=value)
                              for a,value,refs in v["combined"][:2] if value>=.34] for k,v in candidates.items()},sort_keys=True).encode()
    (OUT/"candidates.json").write_bytes(saved)
    summary["candidates_sha256"]=sha256(saved).hexdigest()
    summary["coverage"]={name:sum(any(a==gold[k]["answer"] for a,_,_ in candidates[k][name][:2]) for k in scope)
                         for name in ("literal","arithmetic","combined")}
    (OUT/"metrics.json").write_text(json.dumps(summary,indent=2))
    print("NTO_CHOICE_ARITHMETIC_RESULT",summary["coverage"],{a:v["S"] for a,v in summary["arms"].items()},flush=True)


if __name__=="__main__":
    run()

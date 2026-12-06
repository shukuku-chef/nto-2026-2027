"""Reconcile calendar calculations using complete pairs of dated sources."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/calendar-consensus")
FROZEN_SEED = 6902


def read(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid",verify_integrity=True)


def contents(path,check):
    value=path.read_bytes()
    assert sha256(value).hexdigest()==check
    return json.loads(value)


def program_banks():
    specs=(
        ("calendar-clock-audit","candidates.json","wider","candidate_sha256"),
        ("calendar-e5-roles","candidate-roles.json",None,"candidate_sha256"),
        ("reciprocal-calendar","candidates.json","bridge","sha256"),
        ("extractive-operands","candidates.json","expanded","candidates_sha256"),
    )
    result=[]
    for folder,name,arm,check in specs:
        p=next(x for x in INPUT.rglob(name) if x.parent.name==folder)
        expected=json.loads(p.with_name("metrics.json").read_text())[check]
        rows=contents(p,expected["candidates"] if isinstance(expected,dict) else expected)
        if arm:
            rows={k:options[arm] for k,options in rows.items()}
        result.append(rows)
    return result


def collect(banks,qid,times,asked,score):
    options=[]
    for family,bank in enumerate(banks):
        used=set()
        for rank,entry in enumerate(bank.get(qid,[])[:24]):
            value,valid=score.norm(str(entry[0]),"number")
            pair=tuple(sorted(set(map(int,entry[-1]))))
            if not valid or not isinstance(value,float) or not np.isfinite(value) or len(pair)!=2:
                continue
            assert all(times[p]<=asked for p in pair)
            identity=(value,pair)
            if identity not in used:
                options.append((value,pair,family,rank))
                used.add(identity)
    return options


def offered_value(records,signal,previous,score):
    shapes=defaultdict(list)
    for value,docs,family,rank in records:
        shapes[value].append((docs,family,rank))
    values=[]
    for answer in shapes:
        family={}
        best=(0.,[0.,0.],())
        rows=[row for amount,entries in shapes.items() if score.correct(amount,answer,"number") for row in entries]
        for docs,method,pos in rows:
            relevance=[signal.get(p,0.) for p in docs]
            weight=.61*min(relevance)+.25*max(relevance)+.14/(1+pos)
            if weight>best[0]:
                ordered=tuple(sorted(docs,key=lambda p:(-signal.get(p,0.),p)))
                best=(weight,relevance,ordered)
            family[method]=max(weight,family.get(method,0.))
        grade=best[0]+.10*sum(sorted(family.values(),reverse=True)[1:3])
        values.append((answer,grade,best[2],len(family),min(best[1])))
    if not values:
        return []
    old,valid=score.norm(previous,"number")
    values.sort(key=lambda x:(-x[1],x[0]))
    answer,grade,docs,agreement,min_source=values[0]
    same=valid and score.correct(answer,old,"number")
    prior=max((g for value,g,*_ in values if valid and score.correct(value,old,"number")),default=None)
    runner=next((x[1] for x in values[1:] if not score.correct(x[0],answer,"number")),0.)
    return (format(answer,".10g"),docs,grade,agreement,min_source,same,prior,grade-runner)


def choose(offer,current,mode):
    if not offer:
        return current
    answer,docs,grade,n,weak,same,prior,spread=offer
    if mode=="direct":
        accepted=True
    elif mode=="matched":
        accepted=n>=2 and weak>=.60 and spread>=.075 and (prior is not None or same) and (same or grade-prior>=.075)
    else:
        accepted=n>=3 and weak>=.59 and spread>=.06 and (prior is not None or grade>=.76) and (same or prior is None or grade-prior>=.05)
    if not accepted:
        return current
    evidence=list(dict.fromkeys([*docs,*current["evidence"]]))[:5]
    return dict(answer=current["answer"] if same else answer,evidence=evidence)


def proof_signals():
    metrics=next((p for p in INPUT.rglob("metrics.json") if p.parent.name=="proof-reader"),None)
    if metrics is None:
        return {},{}
    digests=json.loads(metrics.read_bytes())["document_scores"]
    result={}
    for file,value in sorted(digests.items()):
        paths=contents(metrics.with_name(file),value)
        assert not set(paths)&result.keys()
        result.update({k:dict(v) for k,v in paths.items()})
    return result,digests


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    fresh=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    wanted=json.loads(fresh.with_name("metrics.json").read_bytes())["sha256"]
    learned=contents(fresh,wanted)
    scoped=json.loads((story/"independent-story-ranks.json").read_bytes())
    proofs,manifest=proof_signals()
    banks=program_banks()
    sys.path.insert(0,str(data))
    import score,submission
    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    q=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    groups=read(data/"train_groups.csv").group.loc[train.index]
    origin=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    base={k:dict(answer=r.answer,evidence=list(map(int,r.evidence.split()))) for k,r in origin.iterrows()}
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date"]).set_index("post_id")
    times={p:str(d)[:10] for p,d in posts.date.items()}
    if proofs:
        assert set(q.index)==set(proofs)
    gold={g["id"]:g for g in score.load_gold([str(data/"train.csv")])}
    old={k:score.score_item(g,base[k]) for k,g in gold.items()}
    arms={method:origin.copy() for method in ("direct","matched","consensus")}
    if proofs:
        arms["proof"]=origin.copy()
        arms["proof_direct"]=origin.copy()
    diagnostics={}
    for row in q.itertuples():
        k=row.Index
        if row.answer_format!="number" or k not in banks[1]:
            continue
        records=collect(banks,k,times,row.asked_at,score)
        doc_scores=defaultdict(float)
        for ranking in (scoped[k]["raw"],learned[k]["dense"]):
            for position,p in enumerate(ranking[:60]):
                doc_scores[p]+=.5/(1.+position/13.)
        answer=base[k]["answer"]
        pick=offered_value(records,doc_scores,answer,score)
        diagnostics[k]={"rank":pick}
        if proofs:
            signals={p:.70*prob+.30*doc_scores.get(p,0.) for p,prob in proofs[k].items()}
            for p,s in doc_scores.items():
                signals.setdefault(p,.30*s)
            diagnostics[k]["neural"]=offered_value(records,signals,answer,score)
        for method in arms:
            if method in ("proof","proof_direct"):
                policy="consensus" if method=="proof" else "direct"
                pred=choose(diagnostics[k]["neural"],base[k],policy)
            else:
                pred=choose(pick,base[k],method)
            arms[method].loc[k]=pred["answer"]," ".join(map(str,pred["evidence"]))
    scope=train.index.intersection(diagnostics)
    report={"baseline":score.total(old.values()),"scope":len(scope),"proofs":manifest,"arms":{}}
    for mode,frame in arms.items():
        files={}
        for part,subset in (("train",train),("test",test)):
            path=OUT/f"{mode}-{part}.csv"
            out=frame.loc[subset.index]
            out.to_csv(path)
            assert all(times[int(p)]<=subset.at[k,"asked_at"] for k,r in out.iterrows() for p in r.evidence.split())
            assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            if part=="test":
                assert out.index.equals(read(data/"sample_submission.csv").index)
            files[part]=dict(changes=int(out.ne(origin.loc[subset.index]).any(axis=1).sum()),sha256=sha256(path.read_bytes()).hexdigest())
        after={k:score.score_item(item,dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split()))
               for k,item in gold.items()}
        sums=defaultdict(lambda:np.zeros(2))
        for k,r in old.items():
            sums[groups[k]]+=r["w"]*np.array([after[k]["s"]-r["s"],1.])
        blocks=np.array(list(sums.values()))
        resample=blocks[np.random.default_rng(FROZEN_SEED).integers(len(blocks),size=(1200,len(blocks)))].sum(1)
        diff=Counter()
        for k in scope:
            a,b=old[k]["a"]>0,after[k]["a"]>0
            diff["fixed"]+=b and not a
            diff["lost"]+=a and not b
        report["arms"][mode]=dict(S=score.total(after.values()),scope=score.total([after[k] for k in scope]),
             CI=np.quantile(100*resample[:,0]/resample[:,1],[.025,.975]).tolist(),files=files,answers=diff)
    ranked=json.dumps(diagnostics,sort_keys=True).encode()
    (OUT/"strength.json").write_bytes(ranked)
    report["strength_sha256"]=sha256(ranked).hexdigest()
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_CONSENSUS_RESULTS",len(scope),{k:m["S"] for k,m in report["arms"].items()},flush=True)


if __name__=="__main__":
    run()

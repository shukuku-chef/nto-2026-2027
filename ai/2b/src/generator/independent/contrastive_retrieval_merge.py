"""Measure complementary evidence and safely fill unused citation slots."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")/"contrastive-evidence"


def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def unique(ids):
    return list(dict.fromkeys(ids))


def fuse(*ranks):
    votes=defaultdict(float)
    for ranking in ranks:
        for i,pid in enumerate(ranking):
            votes[pid]+=1/(12+i)
    return sorted(votes,key=lambda p:(-votes[p],p))


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    bank=next(INPUT.rglob("independent-story-ranks.json")).parent
    path=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    report=json.loads(path.with_name("metrics.json").read_text())
    assert sha256(path.read_bytes()).hexdigest()==report["sha256"]
    new=json.loads(path.read_text())
    independent=json.loads((bank/"independent-story-ranks.json").read_text())
    sys.path.insert(0,str(data))
    import score
    import submission
    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    base=pd.concat([read(bank/f"pool-followup{s}.csv") for s in ("-oof","")])
    qs=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    labels={item["id"]:item for item in score.load_gold([str(data/"train.csv")])}
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date"]).set_index("post_id")
    date=posts.date.astype(str).to_dict()
    assert set(qs.index)==set(new)==set(independent)==set(base.index)
    ceiling=defaultdict(lambda:np.zeros(6))
    preds={"fill":base.copy(),"last_two":base.copy()}
    mods={name:0 for name in preds}
    for qid,row in qs.iterrows():
        current=base.at[qid,"answer"]
        old=list(map(int,base.at[qid,"evidence"].split()))
        weak=independent[qid]["expansion"][:48]
        learned=new[qid]["adapted"][:48]
        fixed=new[qid]["fixed"][:48]
        assert all(date[p]<=row.asked_at for p in set(old)|set(weak)|set(learned)|set(fixed))
        ordering=fuse(weak[:24],learned[:24],fixed[:24])
        stable=[p for p in ordering if p in weak[:18] and p in learned[:18]]
        if current not in ("skip","no_info"):
            proposal={"fill":unique([*old,*ordering])[:5],
                      "last_two":unique([*old[:3],*stable,*old,*ordering])[:5]}
            for name,ids in proposal.items():
                preds[name].at[qid,"evidence"]=" ".join(map(str,ids))
                mods[name]+=int(ids!=old)
        if qid not in labels:
            continue
        item=labels[qid]
        target=set(item["_G"])
        if not target:
            continue
        methods={"previous_pool":unique([*old,*weak]),"new_pool":unique([*old,*learned]),
                 "union":unique([*old,*weak,*learned]),"fused48":unique([*old,*ordering])[:48]}
        for method,docs in methods.items():
            oracle=[p for p in docs if p in target][:5]
            s=[score.score_item(item,dict(answer=a,evidence=oracle))["s"] for a in (current,item["answer"])]
            stats=np.array([1.,bool(oracle),len(oracle),len(docs),*s])*item["_w"]
            for level in ("all",item["level"],f"{item['level']}/{item['answer_format']}"):
                ceiling[level,method]+=stats

    out={"retrieval_sha256":report["sha256"],"scope":{},"scores":{},"changes":mods}
    for (level,method),(weight,hit,n,sources,keep_answer,perfect) in ceiling.items():
        out["scope"].setdefault(level,{})[method]=dict(hit=100*hit/weight,found=n/weight,
              documents=sources/weight,fixed_answer_oracle=100*keep_answer/weight,answer_oracle=100*perfect/weight)
    def grade(qid,df):
        r=df.loc[qid]
        return score.score_item(labels[qid],dict(answer=r.answer,evidence=r.evidence.split()))
    baseline=[grade(qid,base) for qid in train.index]
    out["baseline"]=score.summarize(baseline)
    for name,pred in preds.items():
        rows=[grade(qid,pred) for qid in train.index]
        if name=="fill":
            assert all(new["s"]>=old["s"] for new,old in zip(rows,baseline,strict=True))
        summary=score.summarize(rows)
        summary["files"]={}
        for part,frame in (("train",train),("test",test)):
            p=OUT/f"{name}-{part}.csv"
            result=pred.loc[frame.index]
            assert result.answer.equals(base.loc[frame.index,"answer"])
            if part=="test":
                assert result.index.equals(read(data/"sample_submission.csv").index)
            result.to_csv(p)
            errors=submission.validate_rows(submission.read_csv(p,["qid","answer","evidence"],exact=True),
                        submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            assert not errors, errors[:5]
            summary["files"][part]=dict(changes=int(result.evidence.ne(base.loc[frame.index,"evidence"]).sum()),
                                           sha256=sha256(p.read_bytes()).hexdigest())
        out["scores"][name]=summary
    (OUT/"metrics.json").write_text(json.dumps(out,indent=2))
    print("NTO_EVIDENCE_S",out["baseline"]["S"],{a:b["S"] for a,b in out["scores"].items()},flush=True)


if __name__=="__main__":
    run()

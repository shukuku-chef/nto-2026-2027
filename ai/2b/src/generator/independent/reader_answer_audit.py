"""Audit whether the paired reader found new answers or just changed citations."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


INPUT=Path("/kaggle/input")
OUT=Path("/kaggle/working")/"reader-answer-audit"
SEED=8125


def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def load(path):
    return json.loads(path.read_text())


def equivalent(a,b,fmt,score):
    x,good=score.norm(a,fmt)
    y,valid=score.norm(b,fmt)
    return good and valid and score.correct(x,y,fmt)


def paired(p,q):
    rows=[]
    for a,b in zip(p,q,strict=True):
        assert a["qid"]==b["qid"] and a["w"]==b["w"]
        rows.append([a["w"]*(b["s"]-a["s"]),a["w"]])
    blocks=np.array(rows)
    draws=np.random.default_rng(SEED).integers(0,len(blocks),(3000,len(blocks)))
    values=blocks[draws].sum(1)
    return np.quantile(100*values[:,0]/values[:,1],[.025,.975]).tolist()


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    alternatives=next(INPUT.rglob("factorized-input.json")).parent/"alternatives"
    path=next(INPUT.rglob("answer-pairs.jsonl")).parent
    spec=load(path/"metrics.json")
    packet=(path/"packets.json").read_bytes()
    assert sha256(packet).hexdigest()==spec["packet_sha256"]
    cases=json.loads(packet)
    pairs=[json.loads(line) for line in (path/"answer-pairs.jsonl").read_text().splitlines()]
    assert len(cases)==len(pairs)==32
    sys.path.insert(0,str(data))
    import score
    train=read(data/"train.csv")
    groups=read(data/"train_groups.csv").group
    assert len({groups.at[x["qid"]] for x in cases})==len(cases)
    official={i["id"]:i for i in score.load_gold([str(data/"train.csv")])}
    dates=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date"]).set_index("post_id").date.astype(str).to_dict()
    archive=read(story/"pool-followup-oof.csv")
    bank=[read(p) for p in sorted(alternatives.glob("*-oof.csv"))]
    assert len(bank)>=12
    by=defaultdict(lambda:defaultdict(list))
    counts=defaultdict(Counter)
    new_answers=[]
    for case,rec in zip(cases,pairs,strict=True):
        k=case["qid"]
        assert k==rec["qid"]
        label=official[k]
        cutoff=train.at[k,"asked_at"]
        fmt=label["answer_format"]
        target=set(label["_G"])
        base=dict(answer=archive.at[k,"answer"],evidence=[int(v) for v in archive.at[k,"evidence"].split()])
        views={arm:rec[arm] for arm in ("previous","adapted")}
        candidate_answers=[base["answer"],*[t.at[k,"answer"] for t in bank if k in t.index]]
        old_correct=any(equivalent(a,label["answer"],fmt,score) for a in candidate_answers)
        score_base=score.score_item(label,base)
        agreement=equivalent(views["previous"]["answer"],views["adapted"]["answer"],fmt,score)
        agreement_refs=set(views["previous"]["evidence"]) & set(views["adapted"]["evidence"])
        guarded=views["adapted"] if agreement and agreement_refs and views["adapted"]["answer"] not in ("skip","no_info") else base
        for arm,pred in {"archive":base,**views,"agreed_with_reference":guarded}.items():
            if arm in views:
                assert set(pred["evidence"])<=set(case[arm])
                assert all(dates[p]<=cutoff for p in case[arm])
            assert all(dates[p]<=cutoff for p in pred["evidence"])
            item=score.score_item(label,pred)
            correct=item["a"]>0
            gain=item["s"]-score_base["s"]
            if correct and not old_correct and arm in views:
                new_answers.append(dict(qid=k,arm=arm,grounded=item["grounded"],stratum=case["label"]))
            for scope in ("all",case["label"]):
                by[scope][arm].append(item)
                c=counts[scope,arm]
                c["correct"]+=int(correct)
                c["correct_new"]+=int(correct and not old_correct)
                c["correct_new_grounded"]+=int(correct and not old_correct and item["grounded"])
                c["fixes"]+=int(correct and score_base["a"]<=0)
                c["breaks"]+=int(not correct and score_base["a"]>0)
                c["positive_delta"]+=int(gain>1e-10)
                c["negative_delta"]+=int(gain<-1e-10)
                c["gold_source_in_input"]+=int(bool(set(case.get(arm,[]))&target)) if arm in views else 0
                c["skip"]+=int(pred["answer"]=="skip")

    metrics={}
    for scope,arms in by.items():
        metrics[scope]={arm:{"S":score.total(p),"n":len(p),"counts":dict(counts[scope,arm]),
                             "delta_ci_vs_archive":paired(arms["archive"],p)} for arm,p in arms.items()}
        metrics[scope]["adapted"]["delta_ci_vs_previous"]=paired(arms["previous"],arms["adapted"])
    result=dict(source_sha256=spec["packet_sha256"],archived_models=len(bank),metrics=metrics,new_answers=new_answers)
    (OUT/"metrics.json").write_text(json.dumps(result,indent=2))
    print("NTO_READER_NOVELTY",{k:(v["S"],v["counts"]["correct_new"]) for k,v in metrics["all"].items()},flush=True)


if __name__=="__main__":
    main()

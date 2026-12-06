"""Reduce repeated coverage of the same event in the reader context."""

from collections import Counter
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/isolated-diverse-context")


def sort_context(ordered, confidence, similarity, nearby, strength):
    remaining = np.ones(len(ordered),dtype=bool)
    duplicates = np.zeros(len(ordered),dtype=np.float32)
    result = []
    for _ in ordered:
        priority = np.where(remaining, confidence-strength*duplicates, -np.inf)
        i = int(priority.argmax())
        remaining[i] = False
        result.append(ordered[i])
        redundancy = np.maximum(0,(similarity[i]-.86)/.14)*nearby[i]
        duplicates = np.maximum(duplicates,redundancy)
    return result


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    sys.path.insert(0,str(data))
    import score

    broad_path=next(INPUT.rglob("rankings.json"))
    broad=json.loads(broad_path.read_text())
    near=json.loads(next(INPUT.rglob("neighbors.json")).read_text())["several-anchors"]
    pool=json.loads(next(INPUT.rglob("pools.json")).read_text())
    asked=pd.read_csv(broad_path.parent/"held-questions.csv",dtype=str,keep_default_na=False).set_index("qid")
    assert set(asked.index)==set(pool)==set(near) and len(asked)==200
    corpus=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date"]).set_index("post_id")
    days=pd.to_datetime(corpus.date).to_numpy(dtype="datetime64[D]")
    indices={p:i for i,p in enumerate(corpus.index)}
    stored=np.load(next(INPUT.rglob("archive-vectors.npy")),mmap_mode="r")
    n=len(pd.read_csv(data/"train.csv",usecols=["qid"]))
    docs=stored[n:]
    assert len(docs)==len(corpus)
    choices={kind:{} for kind in ("interleaved","fused","diverse","more-diverse")}
    with threadpool_limits(limits=3):
        for key,row in asked.iterrows():
            old=pool[key]["shadow"]["evidence"]
            values=(broad["temporal"][key],near[key],broad["lexical"][key],pool[key]["sources"],broad["e5"][key])
            channels=(.32,.19,.15,.22,.12)
            cap=128
            order=list(dict.fromkeys([*old[:3],*(p for block in zip_longest(*values) for p in block if p is not None)]))[:cap]
            loc=np.asarray([indices[p] for p in order])
            assert (days[loc]<=np.datetime64(row.asked_at)).all()
            masses=Counter()
            for weight, stream in zip(channels,values):
                for rank,p in enumerate(stream):
                    masses[p]+=weight/(8+rank)
            for rank,p in enumerate(old[:3]):
                masses[p]+=.20/(5+rank)
            priority=np.asarray([masses[p] for p in order],dtype=np.float32)
            priority/=max(.001,priority.max())
            cosine=docs[loc]@docs[loc].T
            near_time=np.abs((days[loc,None]-days[None,loc]).astype(int))
            nearby=np.where(near_time<=5,1.,np.where(near_time<=21,.5,.15))
            choices["interleaved"][key]=order
            choices["fused"][key]=sort_context(order,priority,cosine,nearby,0.)
            choices["diverse"][key]=sort_context(order,priority,cosine,nearby,.16)
            choices["more-diverse"][key]=sort_context(order,priority,cosine,nearby,.30)
    result_file=OUT/"diverse-ranks.json"
    result_file.write_text(json.dumps(choices,sort_keys=True)+"\n")
    digest=sha256(result_file.read_bytes()).hexdigest()

    labels={g["id"]:g for g in score.load_gold([str(data/"train.csv")]) if g["id"] in asked.index}
    report={}
    for name,pred in choices.items():
        report[name]={}
        for k in (8,12,16,24,32,48,64):
            scores=[]
            unresolved=0
            for key,truth in labels.items():
                provided=set(pred[key][:k])
                refs=[p for p in truth["_G"] if p in provided][:5]
                unresolved+=bool(truth["_G"] and not refs)
                scores.append(score.score_item(truth,dict(answer=truth["answer"],evidence=refs)))
            report[name][k]=dict(ceiling=score.total(scores),missing_first=unresolved)
    (OUT/"metrics.json").write_text(json.dumps(dict(ranks_sha256=digest,variants=report),indent=2)+"\n")
    print({name:{k:v["ceiling"] for k,v in values.items()} for name,values in report.items()},flush=True)


if __name__=="__main__":
    run()

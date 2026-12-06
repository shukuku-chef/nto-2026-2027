"""Measure the best attainable score from already generated candidate files."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


INPUT=Path("/kaggle/input")
OUT=Path("/kaggle/working")/"answer-frontier-audit"
FIELDS=("baseline","rows","old_answer","new_answer","citations","joint","known_answer",
        "answer_coverage_old","answer_coverage_new","citation_hit","count_answers","expanded_values")


def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def load_json(path):
    return json.loads(path.read_text())


def unique(values):
    return list(dict.fromkeys(values))


def read_predictions(path,index):
    table=read(path)
    table=table.reindex(index)
    results={}
    for row in table.itertuples():
        if not isinstance(row.answer,str):
            continue
        results[row.Index]=dict(answer=row.answer,evidence=[int(i) for i in row.evidence.split()])
    return results


def summarize(v):
    weight=v[0]
    return {f:100*float(x/weight) if f not in ("count_answers","expanded_values") else float(x/weight)
            for f,x in zip(FIELDS,v[1:],strict=True)}


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    archived=next(INPUT.rglob("factorized-input.json")).parent/"alternatives"
    retrieval=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    sums=load_json(retrieval.with_name("metrics.json"))
    assert sha256(retrieval.read_bytes()).hexdigest()==sums["sha256"]
    new_ranks=load_json(retrieval)
    prev_ranks=load_json(story/"independent-story-ranks.json")
    sys.path.insert(0,str(data))
    import score
    train=read(data/"train.csv")
    labels={i["id"]:i for i in score.load_gold([str(data/"train.csv")])}
    groups=read(data/"train_groups.csv").group.loc[train.index]
    base=read_predictions(story/"pool-followup-oof.csv",train.index)
    by_id=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date"]).set_index("post_id").date.astype(str).to_dict()
    old_files=sorted(archived.glob("*-oof.csv"))
    additional=[]
    sources=("calendar-pair-rank","calibrated-utility-by-format","contrastive-evidence","numeric-evidence-dependencies")
    for source in sources:
        outputs=[p for p in INPUT.rglob("*-train.csv") if p.parent.name==source]
        assert outputs,source
        additional.extend(sorted(outputs))
    banks=[read_predictions(p,train.index) for p in old_files]
    extras=[read_predictions(p,train.index) for p in additional]
    assert len(banks)>=12 and set(base)==set(train.index)
    print("NTO_FRONTIER_PACKS",len(banks),len(extras),flush=True)
    mapping={"scopes":{},"cases":{},"sources":{"old":[p.name for p in old_files],
             "new":[f"{p.parent.name}/{p.name}" for p in additional]},"retrieval_sha256":sums["sha256"]}
    ctr=defaultdict(lambda:np.zeros(len(FIELDS)+1))
    read_order=dict(zip(train.index,range(len(train))))

    def item_score(item,answer,evidence):
        return score.score_item(item,dict(answer=answer,evidence=evidence))["s"]

    def correct(item,answer):
        a,valid=score.norm(answer,item["answer_format"])
        b,_=score.norm(item["answer"],item["answer_format"])
        return valid and score.correct(a,b,item["answer_format"])

    for k,item in labels.items():
        prev=base[k]
        cutoff=train.at[k,"asked_at"]
        prior=[prev,*[b[k] for b in banks if k in b]]
        enriched=[*prior,*[b[k] for b in extras if k in b]]
        # A legacy answer can be audited without importing a future-dated citation.
        prior=[dict(answer=r["answer"],evidence=[p for p in r["evidence"] if by_id[p]<=cutoff]) for r in prior]
        enriched=[dict(answer=r["answer"],evidence=[p for p in r["evidence"] if by_id[p]<=cutoff]) for r in enriched]
        have=unique([p for r in enriched for p in r["evidence"]]+prev_ranks[k]["expansion"][:48]+new_ranks[k]["adapted"][:48])
        assert all(by_id[p]<=cutoff for p in have)
        target=set(item["_G"])
        available=[p for p in have if p in target][:5]
        answer_old=unique([r["answer"] for r in prior])
        answer_new=unique([r["answer"] for r in enriched])
        # The scorer defines numerical tolerance relative to the gold value.
        fixed=item_score(item,prev["answer"],prev["evidence"])
        best_row=max([fixed,*[score.score_item(item,r)["s"] for r in enriched]])
        old_bound=max([fixed,*[item_score(item,a,prev["evidence"]) for a in answer_old]])
        answer_bound=max([fixed,*[item_score(item,a,prev["evidence"]) for a in answer_new]])
        cite_bound=item_score(item,prev["answer"],available)
        oracle=max([fixed,*[item_score(item,a,available) for a in answer_new]])
        known=item_score(item,item["answer"],available)
        old_hit=any(correct(item,a) for a in answer_old)
        new_hit=any(correct(item,a) for a in answer_new)
        v=item["_w"]*np.array([1.,fixed,best_row,old_bound,answer_bound,cite_bound,oracle,known,
                        old_hit,new_hit,bool(available) or not target,len(answer_new),len(set(answer_new)-set(answer_old))])
        for scope in ("all",item["level"],item["answer_format"],f"{item['level']}/{item['answer_format']}"):
            ctr[scope]+=v
        mapping["cases"][k]=dict(order=read_order[k],group=groups.at[k],format=item["answer_format"],level=item["level"],
                    weight=item["_w"],answer_missing=not new_hit,citation_missing=bool(target and not available),
                    baseline=fixed,row_ceiling=best_row,answer_ceiling=answer_bound,joint_ceiling=oracle,known_answer_ceiling=known)
    mapping["scopes"]={scope:summarize(v) for scope,v in ctr.items()}
    case_payload=json.dumps(mapping["cases"],sort_keys=True).encode()
    mapping["case_sha256"]=sha256(case_payload).hexdigest()
    (OUT/"item-frontier.json").write_bytes(case_payload)
    (OUT/"metrics.json").write_text(json.dumps({k:v for k,v in mapping.items() if k!="cases"},indent=2))
    print("NTO_ANSWER_FRONTIER",mapping["scopes"]["all"],flush=True)


if __name__=="__main__":
    run()

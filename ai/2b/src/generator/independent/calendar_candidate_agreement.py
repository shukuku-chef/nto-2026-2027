"""Measure calendar agreement rules on saved story-held predictions."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def load(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def combine(first, second):
    shared = [pid for pid in first[1][:2] if pid in second[1][:2]]
    return first[0], list(dict.fromkeys(shared + first[1] + second[1]))[:5]


def agreement(small, large, large_event, sources):
    supported = small[0] == large[0] and small[0] != "skip" and set(small[1][:2]) & set(large[1][:2])
    evidence = combine(small, large) if supported else small
    new_sources = (set(large[1][:2]) & set(large_event[1][:2])) - sources
    consensus = large[0] == large_event[0] and large[0] not in ("skip", small[0]) and new_sources
    deeper = combine(large, large_event) if consensus else small
    return evidence, deeper, deeper if consensus else evidence


def delta_interval(grades, baseline, groups):
    story = defaultdict(lambda: [0., 0.])
    for key, row in grades.items():
        weight = row["w"]
        story[groups.at[key]][0] += weight*(row["s"]-baseline[key]["s"])
        story[groups.at[key]][1] += weight
    units = np.asarray(list(story.values()))
    rng = np.random.default_rng(42)
    selected = units[rng.integers(len(units), size=(2000,len(units)))].sum(axis=1)
    return [float(x) for x in np.quantile(100*selected[:,0]/selected[:,1],[.025,.975])]


def run(data, rankings, saved):
    sys.path.insert(0,str(data))
    import score

    inputs = [load(saved/f"{name}.csv") for name in ("publication-24","publication-64","event-64")]
    assert all(set(table.index)==set(inputs[0].index) for table in inputs)
    gold = {item["id"]:item for item in score.load_gold([str(data/"train.csv")]) if item["id"] in inputs[0].index}
    groups = load(data/"train_groups.csv")["group"]
    shallow = {}
    for fold in range(4):
        pool = json.loads((rankings/f"fold-{fold}"/"context-ranks.json").read_text())["cover-all"]
        assert not set(pool)&set(shallow)
        shallow.update({key:set(pids[:24]) for key,pids in pool.items()})
    assert len(shallow)==800 and len(gold)==83

    outputs = {name:{} for name in ("publication-24","agreement-evidence","deeper-consensus","both")}
    for key in gold:
        picks = [(table.at[key,"answer"],list(map(int,table.at[key,"evidence"].split()))) for table in inputs]
        values = (picks[0],*agreement(*picks,shallow[key]))
        for table,pred in zip(outputs.values(),values,strict=True):
            table[key] = pred

    report = {}
    baseline = None
    for name,pred in outputs.items():
        grades = {key:score.score_item(item,dict(answer=pred[key][0],evidence=pred[key][1])) for key,item in gold.items()}
        if baseline is None:
            baseline = grades
        total_weight = sum(r["w"] for r in grades.values())
        report[name] = dict(n=len(grades), weighted_raw=100*sum(r["w"]*r["s"] for r in grades.values())/total_weight,
            grounded_correct=sum(r["a"]>0 and r["grounded"] for r in grades.values()),
            changes=sum(p!=outputs["publication-24"][k] for k,p in pred.items()),
            paired_ci95=delta_interval(grades,baseline,groups))
    path = saved/"agreement.json"
    path.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)
    print("Calendar agreement SHA256",sha256(path.read_bytes()).hexdigest(),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data","rankings","saved"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    run(args.data,args.rankings,args.saved)

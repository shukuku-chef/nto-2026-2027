"""Compare complete 2B variants by the official scorer and story bootstrap."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

CONTENT=Path("/content")
DATA=CONTENT/"nto-fourth-linear/assets/reference/2b/overnight/data"
OUT=CONTENT/"operation-reader"
sys.path.insert(0,str(DATA))
import score


def read(path):
    with path.open(newline="") as stream:
        return {r["qid"]:{"answer":r["answer"],"evidence":r["evidence"].split()} for r in csv.DictReader(stream)}


def main():
    old=read(CONTENT/"pool-followup-results/pool-followup-oof.csv")
    new=read(OUT/"merge-train.csv")
    labels=score.load_gold([str(DATA/"train.csv")])
    groups=pd.read_csv(DATA/"train_groups.csv",dtype=str).set_index("qid").group
    assert len(labels)==len(old)==len(new)==800
    assert set(old)==set(new)==set(groups.index)
    left,right=([score.score_item(item,p[item["id"]]) for item in labels] for p in (old,new))
    delta=np.array([[a["w"],a["w"]*(b["s"]-a["s"])] for a,b in zip(left,right)])
    blocks=pd.DataFrame(delta,index=[groups.at[item["id"]] for item in labels]).groupby(level=0).sum().to_numpy()
    rep=blocks[np.random.default_rng(42).integers(len(blocks),size=(4000,len(blocks)))].sum(1)
    report={
        "n":len(labels),"groups":len(blocks),"incumbent":score.total(left),"candidate":score.total(right),
        "replacements":sum(old[item["id"]]!=new[item["id"]] for item in labels),
        "paired_ci":(100*np.quantile(rep[:,1]/rep[:,0],[.025,.975])).tolist(),
    }
    (OUT/"compare-operation.json").write_text(json.dumps(report,indent=2))
    print("NTO_OP_COMPARE",json.dumps(report),flush=True)


if __name__=="__main__":
    main()

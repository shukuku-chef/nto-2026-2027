"""Measure complementary evidence coverage after freezing candidate lists."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

CONTENT = Path("/content")
DATA = CONTENT/"nto-fourth-linear/assets/reference/2b/overnight/data"
BANK = CONTENT/"nto-frontier"
OUT = CONTENT/"independent-retrieval"
sys.path.insert(0,str(DATA))
import score


def load(path):
    return json.loads(path.read_text())


def run():
    train = pd.read_csv(DATA/"train.csv",dtype=str,keep_default_na=False).set_index("qid")
    pred = pd.read_csv(CONTENT/"pool-followup-results/pool-followup-oof.csv",dtype=str,
                       keep_default_na=False).set_index("qid")
    posts = pd.read_parquet(DATA/"corpus.parquet",columns=["post_id","date"]).set_index("post_id").date.astype(str)
    independent = load(OUT/"ranks.json")
    banks = [load(BANK / f"{n}-search-lists.json") for n in ("planned","passage")]
    links = [load(BANK / f"{n}-candidates.json") for n in ("link","event-links")]
    rare = load(CONTENT/"pool-followup-results/rare-entity-candidates.json")
    ranked = {}
    for qid, row in train.iterrows():
        incumbent = list(map(int,pred.at[qid,"evidence"].split()))
        archive = [*incumbent,*(p for bank in banks for p in bank[qid]["rank"][:24]),
                   *(p for bank in links for p in bank[qid][:12]),*rare[qid][:20]]
        strict = independent[qid]["expansion"][:48]
        archive = list(dict.fromkeys(map(int,archive)))
        union = list(dict.fromkeys([*archive,*strict]))
        assert all(posts.at[p]<=row.asked_at for p in union)
        ranked[qid] = {"archived":archive,"independent":strict,"union":union}
    fingerprint = hashlib.sha256(json.dumps(ranked,sort_keys=True).encode()).hexdigest()
    stats = defaultdict(lambda:np.zeros(6))
    for gold in score.load_gold([str(DATA/"train.csv")]):
        qid = gold["id"]
        target = set(gold["_G"])
        for arm, pids in ranked[qid].items():
            hits = [p for p in pids if p in target]
            if target:
                ap = min(len(hits),5)/min(len(target),5)
            else:
                ap = float(gold["answer"]=="no_info")
            ceiling = score.score_item(gold,{"answer":gold["answer"],"evidence":hits[:5]})["s"]
            value = np.array([1,bool(hits) if target else 1,len(hits),ap,ceiling,len(pids)])*gold["_w"]
            for key in ["all",gold["level"],f"{gold['level']}/{gold['answer_format']}"]:
                stats[(key,arm)]+=value
    report = {"sha256":fingerprint,"strata":{}}
    for (key,arm),(w,hit,mean,ap,ceiling,n) in stats.items():
        report["strata"].setdefault(key,{})[arm] = {
            "hit":100*hit/w, "mean_citations":mean/w, "AP_oracle":100*ap/w,
            "perfect_answer_S":100*ceiling/w,"documents":n/w}
    (OUT/"union-audit.json").write_text(json.dumps(report,indent=2))
    print("NTO_UNION",json.dumps(report),flush=True)


if __name__=="__main__":
    run()

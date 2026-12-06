"""Fit E5 query adaptation and tune its background penalty together."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from contrastive_background import evaluate, local_background, normalize, rank, read, utility
from contrastive_retrieval import fit_query_encoder


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/trained-contrastive-background")
SEED = 7053
ALPHAS = (0., .20, .50, .85, 1.30)
PENALTIES = (0., .25, .50)
DEPTH = 72


def retrieve(indices, fit, meta, queries, docs, correction, available, asked, groups, params, depth):
    topic = local_background(meta, queries, indices, fit, groups)
    for start in range(0, len(indices), 24):
        rows = indices[start:start+24]
        base = (docs @ queries[rows].T).T
        trained = (docs @ correction[rows].T).T
        common = (docs @ topic[start:start+24].T).T
        for i, original, shift, penalty in zip(rows,base,trained,common,strict=True):
            allowed = np.flatnonzero(available <= asked[i])
            candidates = {(a,b): rank(original+a*shift-b*penalty, allowed, depth) for a,b in params}
            yield i, candidates


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    sys.path[:0] = [str(data), str(next(INPUT.rglob("split_by_ids.py")).parent)]
    from split_by_ids import reader_folds
    import score

    train,test = [read(data/f"{part}.csv") for part in ("train","test")]
    grouping = read(data/"train_groups.csv").group.loc[train.index]
    groups = grouping.to_numpy()
    question = pd.concat([train,test])
    meta = question.answer_format.to_numpy()
    gold = {item["id"]:item for item in score.load_gold([str(data/"train.csv")])}
    posts = pd.read_parquet(data/"corpus.parquet", columns=["post_id","date"])
    identifiers = posts.post_id.to_numpy()
    locate = {int(p):i for i,p in enumerate(identifiers)}
    truth = [np.unique([locate[p] for p in gold[k]["_G"]]).astype(int) for k in train.index]
    known = [set(row) for row in truth]
    weight = [gold[k]["_w"] for k in train.index]
    asked = pd.to_datetime(question.asked_at).to_numpy(dtype="datetime64[D]")
    available = pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
    archive = next(INPUT.rglob("portable-evaluation.json")).parent / "reference/2b/e5-vectors.npy"
    vectors = np.load(archive, mmap_mode="r")
    assert len(vectors)==len(question)+len(posts) and posts.post_id.is_unique
    query = normalize(np.asarray(vectors[:len(question)],dtype=np.float32))
    docs = normalize(np.asarray(vectors[len(question):],dtype=np.float32))
    path = next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    blob = path.read_bytes()
    assert sha256(blob).hexdigest()==json.loads(path.with_name("metrics.json").read_bytes())["sha256"]
    frozen = json.loads(blob)
    assert set(frozen)==set(question.index)
    baseline = {i:np.array([locate[p] for p in frozen[k]["dense"]],dtype=int) for i,k in enumerate(question.index)}
    assert all((available[r] <= asked[i]).all() for i,r in baseline.items())
    folds = reader_folds(train, grouping, next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(question))))
    params = [(a,b) for a in ALPHAS for b in PENALTIES]
    output = {}
    history = []

    for fold,(fit,held) in enumerate(folds):
        section = GroupShuffleSplit(1,test_size=.27,random_state=SEED+fold)
        a,b = next(section.split(fit,groups=groups[fit]))
        correction = fit_query_encoder(fit[a],query,docs,truth,baseline,SEED+fold)
        gains = defaultdict(float)
        for i,options in retrieve(fit[b],fit[a],meta,query,docs,correction,available,asked,groups,params,5):
            if known[i]:
                for key,order in options.items():
                    gains[key] += weight[i]*utility(order,known[i])
        control = max(((a,0.) for a in ALPHAS),key=lambda p:gains[p])
        joint = max(params,key=lambda p:gains[p])
        correction = fit_query_encoder(fit,query,docs,truth,baseline,SEED+200+fold)
        modes = {"control":control,"joint":joint,"plain_background":(0.,.50),"fixed_joint":(.50,.50)}
        unique = tuple(dict.fromkeys(modes.values()))
        for i,options in retrieve(held,fit,meta,query,docs,correction,available,asked,groups,unique,DEPTH):
            k = question.index[i]
            assert all((available[p]<=asked[i]).all() for p in options.values())
            output[k] = {"raw":frozen[k]["dense"],"prior_adapted":frozen[k]["adapted"],
                         **{name:identifiers[options[key]].astype(int).tolist() for name,key in modes.items()}}
        history.append(dict(fold=fold,fit=len(fit),held=len(held),control=control,joint=joint))
        print("NTO_TRAINED_BACKGROUND_FOLD",fold,control,joint,flush=True)

    coverage, ci = evaluate(output,gold,train,grouping,score)
    _, improvement = evaluate(output,gold,train,grouping,score,reference="control")
    raw = json.dumps(output,sort_keys=True).encode()
    (OUT/"ranks.json").write_bytes(raw)
    report = dict(sha256=sha256(raw).hexdigest(),control_sha256=sha256(blob).hexdigest(), coverage=coverage,
                  paired_difference_ci=ci, paired_against_trained=improvement, folds=history, seed=SEED,
                  versions={"numpy":np.__version__,"pandas":pd.__version__,"torch":torch.__version__})
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_TRAINED_BACKGROUND_RESULT",json.dumps(coverage["all"]),flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=4):
        run()

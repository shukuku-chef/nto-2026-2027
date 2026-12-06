"""Expand dated evidence search using multiple promising document clusters."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from contrastive_background import evaluate, normalize, rank, read


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/cluster-feedback")
DEPTH = 72
SEED = 7639
TIMEUNIT = re.compile(r"д(?:ень|н)|недел|месяц|лет|год|^д[.]?$", re.I)
ELAPSED = re.compile(r"прошл|между|срок|промежут|спустя|интервал|с момента|со дня|с даты|от.+до", re.I)


def centroids(vectors, days, time_split=False):
    n = len(vectors)
    raw_weight = 1/(2+np.arange(n))**.45
    similarity = vectors @ vectors.T
    distance = np.abs((days[:, None]-days).astype(np.int32))

    def center(members):
        weights = raw_weight[members]
        return (weights @ vectors[members])/weights.sum()

    all_center = center(np.arange(n))
    options = np.arange(n)
    centers = []
    for i in range(2):
        if len(options)==0:
            break
        first = options[0]
        member = similarity[first, options]>=.87
        if time_split:
            member &= distance[first, options]<=45
        member[0] = True
        centers.append(center(options[member]))
        without = options[~member]
        if time_split and i==0:
            apart = without[distance[first, without]>=20]
            if len(apart):
                without = apart
        options = without
    if len(centers)==1:
        centers.append(centers[0])
    return np.vstack([all_center, *centers])


def interleave(*lists):
    return list(dict.fromkeys(int(p) for line in zip(*lists, strict=True) for p in line))[:DEPTH]


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    sys.path.insert(0, str(data))
    import score

    train, test = [read(data/f"{part}.csv") for part in ("train", "test")]
    questions = pd.concat([train, test])
    groups = read(data/"train_groups.csv").group.loc[train.index]
    posts = pd.read_parquet(data/"corpus.parquet", columns=["post_id", "date"])
    postings = posts.post_id.to_numpy()
    dates = pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
    asked = pd.to_datetime(questions.asked_at).to_numpy(dtype="datetime64[D]")
    location = {int(p):j for j,p in enumerate(postings)}
    archive = next(INPUT.rglob("portable-evaluation.json")).parent / "reference/2b/e5-vectors.npy"
    vectors = np.load(archive, mmap_mode="r")
    assert len(vectors)==len(questions)+len(posts) and posts.post_id.is_unique
    query = normalize(np.asarray(vectors[:len(questions)], dtype=np.float32))
    docs = normalize(np.asarray(vectors[len(questions):], dtype=np.float32))
    path = next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    blob = path.read_bytes()
    assert sha256(blob).hexdigest()==json.loads(path.with_name("metrics.json").read_bytes())["sha256"]
    raw = json.loads(blob)
    assert set(raw)==set(questions.index)
    output = {}
    indices = []
    timed = 0
    banks = []
    for i,row in enumerate(questions.itertuples()):
        base = raw[row.Index]["dense"]
        assert len(base)==DEPTH and all(dates[location[p]]<=asked[i] for p in base)
        output[row.Index] = {"raw":base, "average":base, "clusters":base, "time_clusters":base}
        if row.answer_format not in ("number", "date"):
            continue
        seeds = np.array([location[p] for p in base[:24]], dtype=int)
        assert np.max(np.diff(docs[seeds] @ query[i]))<=2e-6, row.Index
        global_and_local = centroids(docs[seeds], dates[seeds])
        temporal = row.answer_format=="number" and bool(TIMEUNIT.search(row.unit) and ELAPSED.search(row.question))
        if temporal:
            time_anchors = centroids(docs[seeds], dates[seeds], time_split=True)[1:]
            timed += 1
        else:
            time_anchors = global_and_local[1:]
        refinements = .68*query[i] + .32*np.vstack([global_and_local, time_anchors])
        indices.append(i)
        banks.append(refinements)
    print("NTO_CLUSTER_SEEDS", len(indices), timed, flush=True)
    banks = np.asarray(banks)
    for start in range(0, len(indices), 16):
        subset = indices[start:start+16]
        scoring = (docs @ banks[start:start+16].reshape(-1, docs.shape[1]).T).T.reshape(len(subset), 5, len(docs))
        for i, block in zip(subset, scoring, strict=True):
            k = questions.index[i]
            base = [location[p] for p in output[k]["raw"]]
            allowed = np.flatnonzero(dates <= asked[i])
            a, b, c, d, e = (rank(v, allowed, DEPTH) for v in block)
            refinements = {"average": interleave(base, a), "clusters": interleave(base, b, c),
                           "time_clusters": interleave(base, d, e)}
            for mode, ordering in refinements.items():
                assert len(ordering)==DEPTH and (dates[ordering]<=asked[i]).all()
                output[k][mode] = postings[ordering].astype(int).tolist()
    metrics, paired = evaluate(output, {row["id"]:row for row in score.load_gold([str(data/"train.csv")])},
                               train, groups, score)
    ranks = json.dumps(output, sort_keys=True).encode()
    (OUT/"ranks.json").write_bytes(ranks)
    report = dict(sha256=sha256(ranks).hexdigest(), dense_source=sha256(blob).hexdigest(), coverage=metrics,
                  paired_difference_ci=paired, targeted=len(indices), timed=timed, seed=SEED,
                  versions={"numpy":np.__version__, "pandas":pd.__version__})
    (OUT/"metrics.json").write_text(json.dumps(report, indent=2))
    print("NTO_CLUSTER_RESULT", json.dumps({k:metrics[k] for k in ("number", "heavy/number")}), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()

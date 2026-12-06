"""Compare dated retrieval with penalties for generic archive matches."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits


INPUT = Path("/kaggle/input")
OUTPUT = Path("/kaggle/working/contrastive-background")
DEPTH = 72
SEED = 7639
ARMS = (("raw", 0., 0.), ("global25", .25, 0.), ("global50", .50, 0.),
        ("near25", 0., .25), ("near50", 0., .50), ("combined", .25, .25))


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def rank(response, allowed, n):
    if len(allowed) > n:
        allowed = allowed[np.argpartition(-response[allowed], n-1)[:n]]
    return allowed[np.lexsort((allowed, -response[allowed]))]


def global_background(similarities, fit):
    """The strongest 12 matches to other questions estimate document popularity."""
    background = np.empty(similarities.shape[1], dtype=np.float32)
    n = min(12, len(fit))
    for start in range(0, len(background), 8192):
        end = min(start+8192, len(background))
        slab = similarities[fit, start:end]
        background[start:end] = np.partition(slab, len(fit)-n, axis=0)[-n:].mean(axis=0)
    return background


def local_background(meta, queries, indices, fit, groups):
    """Compare to nearby questions in other stories with the same answer format."""
    affinity = queries[indices] @ queries[fit].T
    sampled = np.zeros((len(indices), queries.shape[1]), dtype=np.float32)
    for j, i in enumerate(indices):
        same_format = meta[i] == meta[fit]
        nearest = rank(affinity[j], np.flatnonzero(same_format & (affinity[j] < .95)), len(fit))
        used = set()
        background = []
        for k in fit[nearest]:
            if groups[k] in used:
                continue
            used.add(groups[k])
            background.append(k)
            if len(background) == 12:
                break
        if background:
            sampled[j] = queries[background].mean(axis=0)
    return sampled


def utility(found, refs):
    hit = 0
    precision = 0.
    for j, p in enumerate(found[:5], 1):
        if p in refs:
            hit += 1
            precision += hit/j
    return .35*bool(hit) + .30*precision/min(len(refs), 5)


def recalculate(indices, fit, meta, queries, docs, similar, allowed, groups):
    assert not set(indices).intersection(fit)
    general = global_background(similar, fit)
    contrast = local_background(meta, queries, indices, fit, groups)
    for offset in range(0, len(indices), 24):
        rows = indices[offset:offset+24]
        local = (docs @ contrast[offset:offset+24].T).T
        for i, common in zip(rows, local, strict=True):
            base = similar[i]
            result = {name: rank(base-global_weight*general-local_weight*common, allowed[i], DEPTH)
                      for name, global_weight, local_weight in ARMS}
            yield i, result


def evaluate(output, official, train, groups, score, reference="raw"):
    totals = defaultdict(lambda: np.zeros(9))
    paired = defaultdict(lambda: defaultdict(lambda: np.zeros(4)))
    for k in train.index:
        item = official[k]
        w = item["_w"]
        target = set(item["_G"])
        if not target:
            continue
        rankings = output[k]
        raw = rankings[reference]
        raw_ap = score.score_item(item, dict(answer=item["answer"], evidence=raw[:5]))["e"]
        raw_hit24 = bool(target & set(raw[:24]))
        raw_utility = utility(raw, target)
        tags = ["all", item["answer_format"], f"{item['level']}/{item['answer_format']}"]
        if len(target)>=2:
            tags.extend(("two_gold", f"two_gold/{item['level']}/{item['answer_format']}"))
        for name, order in rankings.items():
            found = set(order)
            hits = target & found
            ap = score.score_item(item, dict(answer=item["answer"], evidence=order[:5]))["e"]
            oracle = score.score_item(item, dict(answer=item["answer"], evidence=list(hits)[:5]))["s"]
            hits24 = target & set(order[:24])
            vector = w*np.array([1., bool(target & set(order[:5])), bool(hits24), bool(hits), len(hits)/len(target),
                                 ap, oracle, len(hits24)>=2, len(hits)>=2])
            for tag in tags:
                totals[tag, name] += vector
            paired[name][groups[k]] += w*np.array([bool(hits24)-raw_hit24, ap-raw_ap,
                                                  utility(order, target)-raw_utility, 1.])
    summary = defaultdict(dict)
    for (group, method), (w, *values) in totals.items():
        names = ("hit5", "hit24", "hit72", "fraction72", "ap5", "source_ceiling72", "two_hits24", "two_hits72")
        summary[group][method] = {key: 100*float(v)/float(w) for key, v in zip(names, values, strict=True)}
    limits = {}
    for name, samples in paired.items():
        blocks = np.array(list(samples.values()))
        totals_boot = blocks[np.random.default_rng(SEED).integers(len(blocks), size=(1200, len(blocks)))].sum(1)
        ci = np.quantile(100*totals_boot[:, :3]/totals_boot[:, 3:4], [.025, .975], axis=0).T.tolist()
        limits[name] = dict(zip(("hit24", "ap5", "utility5"), ci, strict=True))
    return summary, limits


def run():
    OUTPUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    manifest = next(INPUT.rglob("four-ids-0.json")).parent
    sys.path[:0] = [str(data), str(next(INPUT.rglob("split_by_ids.py")).parent)]
    import score
    from split_by_ids import reader_folds

    train, test = [read(data/f"{part}.csv") for part in ("train", "test")]
    questions = pd.concat([train.answer_format, test.answer_format])
    meta = questions.to_numpy()
    parsed_groups = read(data/"train_groups.csv").group.loc[train.index]
    groups = parsed_groups.to_numpy()
    official = {row["id"]: row for row in score.load_gold([str(data/"train.csv")])}
    posts = pd.read_parquet(data/"corpus.parquet", columns=["post_id", "date"])
    posting = posts.post_id.to_numpy()
    locations = {p:i for i,p in enumerate(posting)}
    target = [{locations[p] for p in official[k]["_G"]} for k in train.index]
    weights = [official[k]["_w"] for k in train.index]
    source = next(INPUT.rglob("portable-evaluation.json")).parent / "reference/2b/e5-vectors.npy"
    vectors = np.load(source, mmap_mode="r")
    assert len(vectors) == len(questions)+len(posts) and posts.post_id.is_unique
    queries = normalize(np.asarray(vectors[:len(questions)], dtype=np.float32))
    docs = normalize(np.asarray(vectors[len(questions):], dtype=np.float32))
    asked = pd.to_datetime(pd.concat([train.asked_at, test.asked_at])).to_numpy(dtype="datetime64[D]")
    available = pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
    allowed = {i: np.flatnonzero(available <= day) for i, day in enumerate(asked)}
    similar = (docs @ queries.T).T.copy()
    print("NTO_BACKGROUND_INDEX", similar.shape, flush=True)

    output = {}
    fold_manifest = []
    folds = reader_folds(train, parsed_groups, manifest)
    folds.append((np.arange(len(train)), np.arange(len(train), len(questions))))
    for fold, (fit, held) in enumerate(folds):
        split = GroupShuffleSplit(n_splits=1, test_size=.28, random_state=SEED+fold)
        a, b = next(split.split(fit, groups=groups[fit]))
        totals = defaultdict(float)
        for i, candidates in recalculate(fit[b], fit[a], meta, queries, docs, similar, allowed, groups):
            if not target[i]:
                continue
            task = "quantitative" if meta[i] in ("number", "date") else "remaining"
            for mode, order in candidates.items():
                totals[task, mode] += weights[i]*utility(order, target[i])
        selected = {task: max((name for name, _, _ in ARMS), key=lambda name: totals[task, name])
                    for task in ("quantitative", "remaining")}
        for i, candidates in recalculate(held, fit, meta, queries, docs, similar, allowed, groups):
            task = "quantitative" if meta[i] in ("number", "date") else "remaining"
            candidates["selected"] = candidates[selected[task]]
            for order in candidates.values():
                assert (available[order] <= asked[i]).all()
            output[questions.index[i]] = {name: posting[order].astype(int).tolist() for name, order in candidates.items()}
        fold_manifest.append(dict(fold=fold, fit=len(fit), held=len(held), selected=selected))
        print("NTO_BACKGROUND_FOLD", fold, selected, flush=True)

    ranks = json.dumps(output, sort_keys=True).encode()
    (OUTPUT/"ranks.json").write_bytes(ranks)
    stats, ci = evaluate(output, official, train, parsed_groups, score)
    report = dict(sha256=sha256(ranks).hexdigest(), seed=SEED, folds=fold_manifest,
                  coverage=stats, paired_difference_ci=ci)
    (OUTPUT/"metrics.json").write_text(json.dumps(report, indent=2))
    print("NTO_BACKGROUND_RESULT", stats["all"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        run()

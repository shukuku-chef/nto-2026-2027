"""Learn the score change of one citation swap on other stories."""

from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/citation-swap-rank")
WORDS = re.compile(r"[а-яa-z0-9]{3,}")
SPLIT = re.compile(r"\s+до\s+|\s+и\s+(?=(?:перв\w*\s+)?(?:сообщен|новост|объявлен|публикац)\w*)")
STOP = set("скольк между всего когда какой этом такой котор после перед здесь тогда своем город очень такое это или для".split())
THRESHOLDS = (0.025, 0.06, 0.12, 0.22, 0.4)


def normalize(text):
    return text.lower().replace("ё", "е")


def tokens(text):
    return {word[:5] for word in WORDS.findall(normalize(text))} - STOP


def shingles(text):
    words = WORDS.findall(normalize(text))
    return set(zip(words, words[1:], words[2:]))


def overlap(left, right):
    return len(left & right) / max(1, len(left))


def jaccard(left, right):
    return len(left & right) / max(1, len(left | right))


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def predict(model, x):
    with threadpool_limits(limits=2):
        return model.predict(x)


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    story = next(INPUT.rglob("independent-story-ranks.json")).parent
    folds_path = next(INPUT.rglob("four-ids-0.json")).parent
    sys.path.insert(0, str(data))
    import score
    import submission

    train, test = [read(data / f"{part}.csv") for part in ("train", "test")]
    qs = pd.concat([train, test])
    groups = read(data / "train_groups.csv")["group"]
    baseline = pd.concat([read(story / f"pool-followup{suffix}.csv") for suffix in ("-oof", "")])
    assert baseline.index.equals(qs.index)
    pool_file = next(p for p in INPUT.rglob("ranks.json") if p.parent.name == "identifier-second-hop")
    rank_file = next(p for p in INPUT.rglob("ranks.json") if p.parent.name == "contrastive-retrieval")
    ranks = json.loads(pool_file.read_bytes())
    contrastive = json.loads(rank_file.read_bytes())
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"]).set_index("post_id")
    docs = posts["text"].to_dict()
    dates = pd.to_datetime(posts["date"]).dt.date.to_dict()
    gold = {item["id"]: item for item in score.load_gold([str(data / "train.csv")])}
    old_scores = {key: score.score_item(item, dict(answer=baseline.at[key, "answer"],
                                                      evidence=baseline.at[key, "evidence"].split()))
                  for key, item in gold.items()}

    @lru_cache(maxsize=18_000)
    def content(pid):
        text = docs[pid][:1350]
        start = text.split("\n", 1)[0][:180]
        return tokens(text), tokens(start), shingles(text)

    data_by_question = {}
    duplicate_candidates = {}
    for qid, row in qs.iterrows():
        answer = baseline.at[qid, "answer"]
        if answer in {"skip", "no_info"}:
            continue
        old = [int(pid) for pid in baseline.at[qid, "evidence"].split()]
        cutoff = pd.Timestamp(row.asked_at).date()
        views = [ranks[qid]["control"], ranks[qid]["expanded"], contrastive[qid]["adapted"][:24]]
        pool = list(dict.fromkeys(pid for ps in views for pid in ps if pid not in old and dates[pid] <= cutoff))
        if not pool:
            continue
        qterms = tokens(row.question)
        axes = [tokens(piece) for piece in SPLIT.split(normalize(row.question), maxsplit=1)]
        if len(axes) != 2 or any(len(side) < 2 for side in axes):
            axes = []
        prior = {pid: content(pid) for pid in old}
        order = [{pid: 1 / (1 + i) for i, pid in enumerate(view)} for view in views]
        candidates, features, extras = [], [], []
        for incoming in pool:
            body, head, bits = content(incoming)
            distance = (cutoff - dates[incoming]).days
            ranks_here = [view.get(incoming, 0) for view in order]
            close = max((jaccard(bits, p[2]) for p in prior.values()), default=0.0)
            same_day = sum(dates[incoming] == dates[pid] for pid in old)
            for position in ((0, 4) if len(old) == 5 else (len(old),)):
                remove = old[position] if len(old) == 5 else None
                updated = list(old)
                if remove is not None:
                    updated[position] = incoming
                else:
                    updated.append(incoming)
                rest = [pid for pid in old if pid != remove]
                dropped = prior[remove][0] if remove is not None else set()
                gain = overlap(qterms, body) - overlap(qterms, dropped)
                polarity = bool(re.search(r"закры|откры|состо|заверш|запуст", docs[incoming][:280]))
                base = [gain, overlap(qterms, body), overlap(qterms, head), *ranks_here,
                        sum(value > 0 for value in ranks_here), math.log1p(distance), position, len(old), polarity,
                        *(row.answer_format == fmt for fmt in ("number", "yesno", "status", "date", "choice"))]
                previous = [max((overlap(axis, prior[pid][0]) for pid in rest), default=0.0) for axis in axes]
                fills = [overlap(axis, body) - score_before for axis, score_before in zip(axes, previous)]
                structural = [close, same_day, bool(axes), max(fills, default=0.0),
                              min(fills, default=0.0), max(0, len(qterms & body - dropped)),
                              max((jaccard(bits, prior[pid][2]) for pid in rest), default=0.0)]
                candidates.append(updated)
                features.append(base)
                extras.append(structural)
                if position == 4 and len(rest) >= 3 and not axes and gain >= 0:
                    same_as_first = max((jaccard(bits, prior[pid][2]) for pid in rest[:2]
                                         if dates[pid] == dates[incoming]), default=0.0)
                    dropped_overlap = (max((jaccard(prior[remove][2], prior[pid][2]) for pid in rest[:2]
                                            if dates[pid] == dates[remove]), default=0.0)
                                       if remove is not None else 0.0)
                    if same_as_first >= .18 and same_as_first >= dropped_overlap + .1:
                        choices = duplicate_candidates.setdefault(qid, [])
                        reward = score.score_item(gold[qid], dict(answer=answer, evidence=updated))["s"] - old_scores[qid]["s"] if qid in gold else 0
                        choices.append((same_as_first, gain, updated, reward))
        delta = [score.score_item(gold[qid], dict(answer=answer, evidence=refs))["s"] - old_scores[qid]["s"]
                 for refs in candidates] if qid in gold else []
        data_by_question[qid] = (candidates, features, extras, delta)

    def fit(keys, augmented):
        samples, rewards, weights = [], [], []
        for key in sorted(keys & data_by_question.keys()):
            refs, x, extra, y = data_by_question[key]
            samples.extend([a + b if augmented else a for a, b in zip(x, extra)])
            rewards.extend(y)
            weights.extend([gold[key]["_w"] / len(refs)] * len(refs))
        model = HistGradientBoostingRegressor(max_iter=100, learning_rate=.055, max_leaf_nodes=9,
                                              min_samples_leaf=65, l2_regularization=1.5, random_state=42)
        with threadpool_limits(limits=2):
            model.fit(samples, rewards, sample_weight=np.asarray(weights) / np.mean(weights))
        return model

    def choose(key, augmented, model):
        refs, x, extras, values = data_by_question[key]
        candidates = [a + b if augmented else a for a, b in zip(x, extras)]
        probabilities = predict(model, candidates)
        which = int(np.argmax(probabilities))
        return refs[which], float(probabilities[which]), values[which] if values else None

    def threshold(fit_keys, augmented, salt):
        in_cal = {group for group in groups.loc[sorted(fit_keys)]
                  if int(sha256(f"{salt}/{group}".encode()).hexdigest()[:8], 16) % 4 == 0}
        inner = {key for key in fit_keys if groups[key] not in in_cal}
        calibration = fit_keys - inner
        model = fit(inner, augmented)
        outcomes = [(chosen, gain, gold[key]["_w"], groups[key]) for key in sorted(calibration & data_by_question.keys())
                    for _, chosen, gain in [choose(key, augmented, model)]]
        possibilities = []
        for cutoff in THRESHOLDS:
            deltas = [gain * weight for conf, gain, weight, group in outcomes if conf >= cutoff]
            stories = {group for conf, gain, weight, group in outcomes if conf >= cutoff}
            if len(stories) >= 5 and sum(deltas) > .3 and sum(delta < 0 for delta in deltas) <= sum(delta > 0 for delta in deltas):
                possibilities.append((sum(deltas), cutoff))
        return max(possibilities, default=(0.0, math.inf))[1]

    all_train = set(train.index)
    folds, seen = [], set()
    for i in range(4):
        held = set(json.loads((folds_path / f"four-ids-{i}.json").read_bytes()))
        fit_keys = all_train - held
        assert seen.isdisjoint(held) and set(groups.loc[sorted(fit_keys)]).isdisjoint(groups.loc[sorted(held)])
        seen.update(held)
        folds.append((fit_keys, held))
    assert seen == all_train
    folds.append((all_train, set(test.index)))
    output = {}
    thresholds = {}
    for augmented in (False, True):
        name = "structural" if augmented else "control"
        predictions = baseline.copy()
        thresholds[name] = []
        for i, (fit_keys, held) in enumerate(folds):
            min_gain = threshold(fit_keys, augmented, i)
            thresholds[name].append(min_gain if math.isfinite(min_gain) else None)
            if not math.isfinite(min_gain):
                continue
            trained = fit(fit_keys, augmented)
            for key in sorted(held & data_by_question.keys()):
                refs, gain, _ = choose(key, augmented, trained)
                if gain >= min_gain:
                    predictions.at[key, "evidence"] = " ".join(map(str, refs))
        output[name] = predictions

    clones = baseline.copy()
    thresholds["duplicate-only"] = []
    for fitting, held in folds:
        selection = {key: max(rows, key=lambda x: (x[0], x[1], tuple(-p for p in x[2])))
                     for key, rows in duplicate_candidates.items()}
        cutoffs = []
        for cutoff in (.18, .24, .32, .42, .55):
            resets = [(key, selection[key][3]) for key in fitting & selection.keys()
                      if selection[key][0] >= cutoff]
            gain = sum(gold[key]["_w"] * delta for key, delta in resets)
            if gain > 0 and len({groups[key] for key, _ in resets}) >= 4:
                cutoffs.append((gain, cutoff))
        take = max(cutoffs, default=(0.0, math.inf))[1]
        thresholds["duplicate-only"].append(take if math.isfinite(take) else None)
        for key in sorted(held & selection.keys()):
            if selection[key][0] >= take:
                clones.at[key, "evidence"] = " ".join(map(str, selection[key][2]))
    output["duplicate-only"] = clones

    results = dict(baseline=score.total(list(old_scores.values())), sources={
        str(path.parent.name): sha256(path.read_bytes()).hexdigest() for path in (rank_file, pool_file)
    }, thresholds=thresholds, duplicate_candidates={
        "train": len(duplicate_candidates.keys() & set(train.index)),
        "test": len(duplicate_candidates.keys() & set(test.index)),
    }, arms={})
    for category, result in output.items():
        results["arms"][category] = {}
        for part, frame in zip(("train", "test"), (train, test)):
            path = OUT / f"{category}-{part}.csv"
            sample = result.loc[frame.index]
            sample.to_csv(path)
            assert sample["answer"].equals(baseline.loc[frame.index, "answer"])
            assert not submission.validate_rows(submission.read_csv(path, ["qid", "answer", "evidence"], exact=True),
                submission.read_csv(data / f"{part}.csv", ["qid", "answer_format"]), set(dates))
            assert all(dates[int(pid)] <= pd.Timestamp(frame.at[qid, "asked_at"]).date()
                       for qid, row in sample.iterrows() for pid in row.evidence.split())
            info = dict(eligible=int(sample.index.isin(data_by_question).sum()),
                        changed=int((sample["evidence"] != baseline.loc[frame.index, "evidence"]).sum()),
                        sha256=sha256(path.read_bytes()).hexdigest())
            if part == "train":
                info["S"] = score.total([score.score_item(gold[qid], dict(answer=row.answer, evidence=row.evidence.split()))
                                         for qid, row in sample.iterrows()])
            results["arms"][category][part] = info
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results, flush=True)


if __name__ == "__main__":
    run()

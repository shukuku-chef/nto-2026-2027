"""Fit a reader ensemble only on the 600 development questions."""

from collections import Counter
from hashlib import sha256
import io
import json
import math
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/isolated-reader-vote")
FILES = (
    ("reference/2b/arithmetic-dense.csv", "calculation"),
    ("reference/2b/late.csv", "retrieval"),
    ("reference/cloud-kaggle/2b/dense-tuned.csv", "neural"),
    ("reference/cloud-kaggle/2b/cross.csv", "retrieval"),
    ("reference/2b/overnight/grounded.csv", "neural"),
    ("reference/2b/overnight/witness.csv", "grounded"),
    ("reference/2b/overnight/program.csv", "calculation"),
    ("reference/2b/overnight/quantities.csv", "calculation"),
    ("reference/2b/overnight/proof-reader.csv", "grounded"),
    ("reference/2b/overnight/grounded-support.csv", "neural"),
    ("reference/2b/overnight/timeline.csv", "timeline"),
    ("reference/2b/overnight/clauses.csv", "timeline"),
    ("reference/2b/colab/hybrid.csv", "retrieval"),
)
FORMATS = ("number", "date", "choice", "yesno", "status")
FAMILIES = sorted({family for _, family in FILES})


def read(path_or_stream):
    return pd.read_csv(path_or_stream, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def distance(left, right):
    if isinstance(left, float) and isinstance(right, float):
        if not math.isfinite(left) or not math.isfinite(right):
            return math.inf
        if left == right:
            return 0.0
        return abs(left - right) / max(1e-8, min(abs(left), abs(right)))
    return 0.0 if left == right else math.inf


def pairwise_ci(before, after, groups):
    grouped = {}
    for key, row in before.items():
        group = groups[key]
        weight, gain = grouped.get(group, (0.0, 0.0))
        grouped[group] = weight + row["w"], gain + row["w"] * (after[key]["s"] - row["s"])
    rng = Random(42)
    sample = list(grouped.values())
    estimates = []
    for _ in range(4000):
        draw = rng.choices(sample, k=len(sample))
        estimates.append(100 * sum(gain for _, gain in draw) / sum(weight for weight, _ in draw))
    return np.quantile(estimates, [.025, .975]).tolist()


def run(test_abstention=False):
    output = OUT.with_name("isolated-reader-abstention") if test_abstention else OUT
    output.mkdir(exist_ok=True, parents=True)
    source = next(INPUT.rglob("isolated-readers.zip"), None)
    shadow_file = next(path for path in INPUT.rglob("shadow-trained.csv"))
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    sys.path.insert(0, str(data))
    import score
    import submission

    names = [f"reference/2b/data/{part}.csv" for part in ("train", "test")]
    names.extend(path for path, _ in FILES)
    names.extend(path.removesuffix(".csv") + "-oof.csv" for path, _ in FILES)
    if source:
        with zipfile.ZipFile(source) as bundle:
            inputs = {name: bundle.read(name) for name in names}
    else:
        location = next(p for p in INPUT.rglob("train_groups.csv") if str(p.parent).endswith("reference/2b/data"))
        root = location.parents[3]
        inputs = {name: (root / name).read_bytes() for name in names}

    def packaged(name):
        return read(io.BytesIO(inputs[name]))

    development, held = [packaged(f"reference/2b/data/{part}.csv") for part in ("train", "test")]
    dev_outputs = [packaged(path.removesuffix(".csv") + "-oof.csv") for path, _ in FILES]
    held_outputs = [packaged(path) for path, _ in FILES]
    held_questions = inputs["reference/2b/data/test.csv"]
    (output / "held-questions.csv").write_bytes(held_questions)
    groups = read(data / "train_groups.csv")["group"]
    assert len(development) == 600 and len(held) == 200 and "answer" not in held.columns
    assert set(development.index).isdisjoint(held.index) and set(groups.loc[development.index]).isdisjoint(groups.loc[held.index])
    assert all(set(table.index) == set(development.index) for table in dev_outputs)
    assert all(set(table.index) == set(held.index) for table in held_outputs)
    shadow = read(shadow_file).loc[held.index]
    with TemporaryDirectory() as working:
        fit_file = Path(working) / "train.csv"
        fit_file.write_bytes(inputs["reference/2b/data/train.csv"])
        fit_gold = {item["id"]: item for item in score.load_gold([str(fit_file)])}
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date"]).set_index("post_id")
    dates = posts["date"].astype(str).to_dict()

    def candidate_rows(qid, question, answers):
        fmt = question.answer_format
        values = [score.norm(str(row.at[qid, "answer"]), fmt) for row in answers]
        citations = [[int(pid) for pid in row.at[qid, "evidence"].split()] for row in answers]
        candidates = []
        positions = []
        supports = []
        for i, ((value, valid), refs) in enumerate(zip(values, citations)):
            if not valid or value == "skip" or any(p not in dates or dates[p] > question.asked_at for p in refs):
                continue
            voters = [j for j, (other, valid) in enumerate(values) if valid and distance(value, other) <= .01]
            grouped = Counter(FILES[j][1] for j in voters)
            agreements = Counter(pid for j in voters for pid in set(citations[j]))
            helper = [agreements[pid] for pid in refs]
            features = [len(voters), len(grouped), len(refs), max(helper, default=0),
                        np.mean(helper) if helper else 0, bool(refs and helper[0] >= 2),
                        value in {"promised", "no_info"}, i,
                        *(fmt == key for key in FORMATS),
                        *(grouped[family] for family in FAMILIES)]
            candidates.append(dict(answer=answers[i].at[qid, "answer"], evidence=refs))
            positions.append(features)
            supports.append(len(grouped))
        return candidates, positions, supports

    X, y, weights = [], [], []
    for qid, row in development.iterrows():
        candidates, features, _ = candidate_rows(qid, row, dev_outputs)
        if not candidates:
            continue
        X.extend(features)
        y.extend(score.score_item(fit_gold[qid], offer)["s"] for offer in candidates)
        weights.extend([fit_gold[qid]["_w"] / len(candidates)] * len(candidates))
    model = HistGradientBoostingRegressor(max_iter=130, max_leaf_nodes=9, learning_rate=.055,
                                          min_samples_leaf=55, l2_regularization=1.5, random_state=42)
    with threadpool_limits(limits=2):
        model.fit(X, y, sample_weight=np.asarray(weights) / np.mean(weights))
    policies = ("abstain", "unconfirmed") if test_abstention else ("direct", "guarded", "citations")
    programs = {policy: shadow.copy() for policy in policies}
    skip = dict(answer="skip", evidence=[])
    skip_utility = score.score_item(next(iter(fit_gold.values())), skip)["s"]
    attempts = 0
    for qid, row in held.iterrows():
        options, metadata, supports = candidate_rows(qid, row, held_outputs)
        if not options:
            continue
        with threadpool_limits(limits=2):
            prediction = model.predict(metadata)
        if test_abstention:
            if max(prediction) < skip_utility:
                programs["abstain"].loc[qid] = ("skip", "")
            base_value, base_valid = score.norm(shadow.at[qid, "answer"], row.answer_format)
            supporting = [j for j, candidate in enumerate(options)
                          if base_valid and distance(score.norm(candidate["answer"], row.answer_format)[0],
                                                     base_value) <= .01]
            if supporting and max(prediction[j] for j in supporting) < skip_utility:
                programs["unconfirmed"].loc[qid] = ("skip", "")
            continue
        idx = int(np.argmax(prediction))
        suggested = options[idx]
        text = " ".join(map(str, suggested["evidence"]))
        programs["direct"].loc[qid] = (suggested["answer"], text)
        base, _ = score.norm(shadow.at[qid, "answer"], row.answer_format)
        value, _ = score.norm(suggested["answer"], row.answer_format)
        same = distance(value, base) <= .01
        if prediction[idx] >= .72 and supports[idx] >= 3:
            attempts += 1
            programs["guarded"].loc[qid] = (suggested["answer"], text)
        if same and prediction[idx] >= .68 and supports[idx] >= 3:
            fresh = suggested["evidence"] + list(map(int, shadow.at[qid, "evidence"].split()))
            programs["citations"].at[qid, "evidence"] = " ".join(map(str, list(dict.fromkeys(fresh))[:5]))

    held_gold = {item["id"]: item for item in score.load_gold([str(data / "train.csv")]) if item["id"] in held.index}
    def scored(table):
        return {key: score.score_item(item, dict(answer=table.at[key, "answer"],
                                               evidence=table.at[key, "evidence"].split()))
                for key, item in held_gold.items()}

    before = scored(shadow)
    result = dict(development=len(development), held=len(held), held_stories=int(groups.loc[held.index].nunique()),
                  baseline=score.total(list(before.values())), attempts=attempts, arms={},
                  source_sha256={name: sha256(value).hexdigest() for name, value in inputs.items()},
                  shadow_sha256=sha256(shadow_file.read_bytes()).hexdigest())
    for mode, predictions in programs.items():
        path = output / f"{mode}.csv"
        predictions.to_csv(path)
        assert not submission.validate_rows(submission.read_csv(path, ["qid", "answer", "evidence"], exact=True),
            submission.read_csv(output / "held-questions.csv", ["qid", "answer_format"]), set(dates))
        assert all(dates[int(pid)] <= held.at[qid, "asked_at"] for qid, row in predictions.iterrows()
                   for pid in row.evidence.split())
        after = scored(predictions)
        result["arms"][mode] = dict(S=score.total(list(after.values())), CI=pairwise_ci(before, after, groups),
                                     changes=int((predictions != shadow).any(axis=1).sum()),
                                     sha256=sha256(path.read_bytes()).hexdigest())
    if test_abstention:
        supplied = [score.score_item(item, skip) for item in held_gold.values()]
        maxima = [current if current["s"] >= other["s"] else other
                  for current, other in zip(before.values(), supplied)]
        result["oracle_abstention"] = score.total(maxima)
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    run(test_abstention="--abstain" in sys.argv)

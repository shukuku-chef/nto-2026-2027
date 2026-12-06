"""Cross-fit a gate for changes backed by two calendar endpoints."""

from collections import defaultdict
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/calendar-augmented-gate")
WORD = re.compile(r"[а-яa-z]{4,}")
THRESHOLDS = (0.0, 0.1, 0.2, 0.35, 0.5, float("inf"))


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def words(text):
    return {match[:5] for match in WORD.findall(text.lower().replace("ё", "е"))}


def sources(shortlist, reports, alternate):
    for method, offers in shortlist.items():
        family = "pooled" if method.endswith("-1") else "single"
        for rank, (_, answer, ids) in enumerate(offers[:10], 1):
            yield family, rank, str(answer), tuple(map(int, ids))
    for rank, (answer, ids, _) in enumerate(reports[:10], 1):
        yield "report", rank, str(answer), tuple(map(int, ids))
    for label, sequence in alternate.items():
        for rank, (answer, ids, _) in enumerate(sequence[:10], 1):
            yield label, rank, str(answer), tuple(map(int, ids))


def candidates(row, prior, offered, docs):
    by_amount = defaultdict(list)
    by_pair = defaultdict(list)
    old_refs = tuple(map(int, prior.evidence.split()))
    cutoff = date.fromisoformat(row.asked_at)
    for family, rank, value, pair in offered:
        if len(pair) != 2 or pair[0] == pair[1]:
            continue
        assert all(docs[p][0] <= cutoff for p in pair)
        by_amount[value].append((family, rank, pair))
        by_pair[value, pair].append((family, rank))
    terms = words(row.question)
    parsed_old = prior.answer.replace(".", "", 1).isdigit()
    offers = []
    for (value, pair), evidence in by_pair.items():
        a, b = [docs[p] for p in pair]
        ranks = {family: min((rank for method, rank in evidence if method == family), default=20)
                 for family in ("single", "pooled", "report", "typed", "diverse", "bridge")}
        support = by_amount[value]
        positions = [old_refs.index(p) + 1 if p in old_refs else 0 for p in pair]
        witnesses = {ids for _, _, ids in support}
        features = [
            *(1 / r for r in ranks.values()), len({f for f, _, _ in support}),
            np.log1p(len(witnesses)), min(r for _, r, _ in support) / 10,
            np.log1p(abs((b[0] - a[0]).days)), a[0] <= b[0],
            np.log1p((cutoff - max(a[0], b[0])).days), a[1] == b[1],
            len(a[2] & b[2]) / max(1, min(len(a[2]), len(b[2]))),
            len(terms & a[2]) / max(1, len(terms)), len(terms & b[2]) / max(1, len(terms)),
            *(1 / p if p else 0 for p in positions), value == prior.answer,
            np.log1p(abs(float(value) - float(prior.answer))) if parsed_old else 0,
            parsed_old, "месяц" in row.unit, "недел" in row.unit, "лет" in row.unit,
        ]
        refs = list(dict.fromkeys([*pair, *old_refs]))[:5]
        offers.append((features, dict(answer=value, evidence=refs)))
    return offers


def fit(keys, packets, truth, score, baseline, feature_count):
    features, targets, weights = [], [], []
    for key in keys:
        for x, pred in packets[key]:
            features.append(x[:feature_count])
            row = score.score_item(truth[key], pred)
            targets.append(row["s"] - baseline[key]["s"])
            weights.append(row["w"] / max(1, len(packets[key])))
    return make_pipeline(StandardScaler(), Ridge(alpha=12.0)).fit(
        features, targets, ridge__sample_weight=weights
    ) if features else None


def predict(keys, packets, model, feature_count):
    result = {}
    if model is not None:
        for key in keys:
            if packets[key]:
                x = [row[0][:feature_count] for row in packets[key]]
                values = model.predict(x)
                pick = int(np.argmax(values))
                result[key] = (float(values[pick]), packets[key][pick][1])
    return result


def calibrate(predictions, truth, score, baseline, groups):
    def utility(threshold):
        changes = [(k, pred) for k, (value, pred) in predictions.items() if value > threshold]
        if len({groups.at[k] for k, _ in changes}) < 3:
            return float("-inf")
        return sum(baseline[k]["w"] * (score.score_item(truth[k], pred)["s"] - baseline[k]["s"])
                   for k, pred in changes)
    threshold = max(THRESHOLDS[:-1], key=utility)
    return threshold if utility(threshold) > 0 else float("inf")


def paired(before, after, groups):
    sums = pd.DataFrame(
        [(groups.at[k], row["w"], row["w"] * (after[k]["s"] - row["s"])) for k, row in before.items()],
        columns=["group", "weight", "gain"],
    ).groupby("group").sum().to_numpy()
    resamples = np.random.default_rng(42).integers(len(sums), size=(4000, len(sums)))
    w, gain = sums[resamples].sum(axis=1).T
    return np.quantile(100 * gain / w, [0.025, 0.975]).tolist()


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    story = next(INPUT.rglob("independent-story-ranks.json")).parent
    sys.path[:0] = [str(data), str(next(INPUT.rglob("split_by_ids.py")).parent)]
    import score
    import submission
    from split_by_ids import reader_folds

    bank_paths = [next(INPUT.rglob(name)) for name in ("shortlist-bank.json", "report-endpoint-bank.json", "typed-bank.json", "diverse-bank.json", "bridge-bank.json")]
    banks = [json.loads(path.read_bytes()) for path in bank_paths]
    train, test = [read(data / f"{part}.csv") for part in ("train", "test")]
    groups = read(data / "train_groups.csv")["group"].loc[train.index]
    folds = reader_folds(train, groups, next(INPUT.rglob("four-ids-0.json")).parent)
    frozen = [story / f"pool-followup{suffix}.csv" for suffix in ("-oof", "")]
    base = pd.concat([read(p) for p in frozen])
    q = pd.concat([train, test]).drop(columns=["answer", "evidence", "level"])
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "channel", "text"]).set_index("post_id")
    dates = posts.date.astype(str).str[:10]
    packets = {}
    for row in q.itertuples():
        k = row.Index
        alternate = {name: bank.get(k, []) for name, bank in zip(("typed", "diverse", "bridge"), banks[2:], strict=True)}
        offered = list(sources(banks[0].get(k, {}), banks[1].get(k, []), alternate))
        if not offered:
            packets[k] = []
            continue
        ids = {p for _, _, _, refs in offered for p in refs}
        docs = {p: (date.fromisoformat(dates.at[p]), posts.at[p, "channel"], words(posts.at[p, "text"]))
                for p in ids}
        packets[k] = candidates(row, base.loc[k], offered, docs)
    truth = {item["id"]: item for item in score.load_gold([str(data / "train.csv")])}
    old = {k: score.score_item(item, dict(answer=base.at[k, "answer"], evidence=base.at[k, "evidence"].split()))
           for k, item in truth.items()}
    report = {
        "inputs": {str(p.name): sha256(p.read_bytes()).hexdigest() for p in [*bank_paths, *frozen]},
        "scope": {part: sum(bool(packets[k]) for k in sub.index) for part, sub in (("train", train), ("test", test))},
        "baseline": score.total(list(old.values())),
        "arms": {},
    }
    oracle, missing = {}, 0
    for k, item in truth.items():
        values = [score.score_item(item, pred) for _, pred in packets[k]]
        oracle[k] = max([old[k], *values], key=lambda row: row["s"])
        if values and all(row["a"] <= 0 for row in values):
            missing += 1
    report["oracle_diagnostic"] = dict(score=score.total(list(oracle.values())),
                                       improved=sum(oracle[k]["s"] > old[k]["s"] for k in truth),
                                       without_correct_candidate=missing)
    for arm, feature_count in (("ranks", 9), ("paired", None)):
        frame = base.copy()
        policies = []
        top = {}
        held_sets = [train.index[held] for _, held in folds]
        all_keys = set(train.index)
        for outer in range(5):
            fit_keys = all_keys.difference(held_sets[outer]) if outer < 4 else all_keys
            predictions = {}
            for inner, held in enumerate(held_sets):
                if inner != outer:
                    keys = sorted(fit_keys.difference(held))
                    model = fit(keys, packets, truth, score, old, feature_count)
                    predictions.update(predict(held, packets, model, feature_count))
            threshold = calibrate(predictions, truth, score, old, groups)
            selected = held_sets[outer] if outer < 4 else test.index
            model = fit(sorted(fit_keys), packets, truth, score, old, feature_count)
            proposals = predict(selected, packets, model, feature_count)
            if outer < 4:
                top.update(proposals)
            accepted = {k: p for k, (value, p) in proposals.items() if value > threshold}
            for k, pred in accepted.items():
                frame.loc[k] = pred["answer"], " ".join(map(str, pred["evidence"]))
            policies.append(dict(fold=outer, threshold=None if np.isinf(threshold) else threshold,
                                 changed=len(accepted)))
        new = {k: score.score_item(item, dict(answer=frame.at[k, "answer"], evidence=frame.at[k, "evidence"].split()))
               for k, item in truth.items()}
        ungated = {k: score.score_item(truth[k], top[k][1]) if k in top else old[k] for k in truth}
        rescued = [k for k in top if old[k]["a"] <= 0 < ungated[k]["a"]]
        harmed = [k for k in top if ungated[k]["a"] <= 0 < old[k]["a"]]
        arm_result = dict(ungated_score=score.total(list(ungated.values())), rescued=len(rescued),
                          harmed=len(harmed), score=score.total(list(new.values())), paired_group_ci=paired(old, new, groups),
                          fold_scores=[dict(before=score.total([old[k] for k in keys]),
                                            after=score.total([new[k] for k in keys])) for keys in held_sets],
                          policies=policies, files={})
        for part, sub in (("train", train), ("test", test)):
            path = OUT / f"{arm}-{part}.csv"
            pred = frame.loc[sub.index]
            pred.to_csv(path)
            rows = submission.read_csv(path, ["qid", "answer", "evidence"], exact=True)
            assert not submission.validate_rows(rows, submission.read_csv(data / f"{part}.csv", ["qid", "answer_format"]), set(posts.index))
            assert all(dates.at[int(pid)] <= sub.at[k, "asked_at"] for k, refs in pred.evidence.items() for pid in refs.split())
            if part == "test":
                assert pred.index.equals(read(data / "sample_submission.csv").index)
            arm_result["files"][part] = dict(sha256=sha256(path.read_bytes()).hexdigest(),
                                           changed=int(pred.ne(base.loc[sub.index]).any(axis=1).sum()))
        report["arms"][arm] = arm_result
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    run()

"""Apply the date experiment to the current archive and check the official score."""

from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
DATA = HERE.parent.parent / "data"
SOURCE = HERE / "first-report-claim"
ARCHIVE = HERE / "anniversary-benefits/minutes-today/arithmetic-overlay"
sys.path.insert(0, str(DATA))
import score
import submission


def read(path):
    with path.open(newline="") as file:
        return {row["qid"]: row for row in csv.DictReader(file)}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def evaluate(predictions):
    return {
        item["id"]: score.score_item(item, {
            "answer": predictions[item["id"]]["answer"],
            "evidence": predictions[item["id"]]["evidence"].split(),
        })
        for item in score.load_gold([str(DATA / "train.csv")])
    }


def interval(old, new, groups):
    weights = defaultdict(float)
    gains = defaultdict(float)
    for key, row in old.items():
        group = groups[key]["group"]
        weights[group] += row["w"]
        gains[group] += row["w"] * (new[key]["s"] - row["s"])
    rng = Random(42)
    keys = list(weights)
    runs = []
    for _ in range(4000):
        sampled = rng.choices(keys, k=len(keys))
        runs.append(100 * sum(gains[k] for k in sampled) / sum(weights[k] for k in sampled))
    runs.sort()
    return [runs[100], runs[3899]]


def run():
    posts = pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date"])
    dates = {str(pid): str(day)[:10] for pid, day in zip(posts["post_id"].to_pylist(), posts["date"].to_pylist())}
    post_ids = set(map(int, dates))
    metrics = json.loads((SOURCE / "metrics.json").read_text())
    groups = read(DATA / "train_groups.csv")
    comparison = {}
    for part in ("train", "test"):
        questions = read(DATA / f"{part}.csv")
        current = read(ARCHIVE / f"{part}.csv")
        fixed = read(SOURCE / f"archive-{part}.csv")
        alternative = read(SOURCE / f"agreement-earlier-{part}.csv")
        for arm, name in (("archive", "archive"), ("agreement-earlier", "agreement-earlier")):
            assert digest(SOURCE / f"{name}-{part}.csv") == metrics["arms"][arm]["files"][part]["sha256"]
        assert list(questions) == list(current) == list(fixed) == list(alternative)
        if part == "test":
            assert list(questions) == list(read(DATA / "sample_submission.csv"))
        changes = {key: row for key, row in alternative.items() if row != fixed[key]}
        distinct = {}
        for key, row in changes.items():
            answer = row["answer"]
            found = row["evidence"].split()
            previous = [pid for pid in current[key]["evidence"].split() if dates[pid] == answer]
            assert all(dates[pid] == answer <= questions[key]["asked_at"] for pid in found)
            if set(previous).difference(found):
                links = list(dict.fromkeys(previous + found))[:5]
                distinct[key] = dict(row, evidence=" ".join(links))
        for name, updates in (("frozen", changes), ("distinct-prior-source", distinct)):
            result = current | updates
            assert not submission.validate_rows(result.values(), questions.values(), post_ids)
            assert all(dates[pid] <= questions[key]["asked_at"] for key, row in result.items()
                       for pid in row["evidence"].split())
            path = SOURCE / f"current-{name}-{part}.csv"
            with path.open("w", newline="") as file:
                writer = csv.DictWriter(file, ["qid", "answer", "evidence"], lineterminator="\n")
                writer.writeheader()
                writer.writerows(result.values())
            summary = comparison.setdefault(name, {})
            summary[part] = dict(changed=len(updates), sha256=digest(path))
            if part == "train":
                before, after = evaluate(current), evaluate(result)
                summary.update(before=score.total(list(before.values())), after=score.total(list(after.values())),
                               paired_group_ci=interval(before, after, groups))
    (SOURCE / "current-comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps(comparison))


if __name__ == "__main__":
    run()

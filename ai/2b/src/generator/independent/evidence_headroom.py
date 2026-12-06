"""Measure the best-case contribution of citation selection with answers frozen."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import pyarrow.parquet as pq

from check_first_report import DATA, HERE, digest, read, score

VIEWS = (
    (HERE / "contrastive-retrieval/contrastive-retrieval/ranks.json", "adapted"),
    (HERE / "local-window-retrieval/local-window-retrieval/ranks.json", "background"),
)


def run(predictions_path, output_path):
    predicted = read(predictions_path)
    items = score.load_gold([str(DATA / "train.csv")])
    assert predicted.keys() == {item["id"] for item in items}
    rankings = [(json.loads(path.read_text()), key) for path, key in VIEWS]
    posts = pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date"])
    dates = {pid: str(day)[:10] for pid, day in zip(posts["post_id"].to_pylist(), posts["date"].to_pylist())}
    groups = defaultdict(list)

    for item in items:
        key = item["id"]
        answer = predicted[key]["answer"]
        current = [int(p) for p in predicted[key]["evidence"].split()]
        available = set(current)
        for ranking, label in rankings:
            available.update(p for p in ranking[key][label][:24] if dates[p] <= item["asked_at"])
        legal = [p for p in item["_G"] if dates[p] <= item["asked_at"]]
        reachable = [p for p in legal if p in available]
        results = [score.score_item(item, dict(answer=answer, evidence=refs))
                   for refs in (current, reachable, legal)]
        groups["all"].append(results)
        groups[f'{item["level"]}/{item["answer_format"]}'].append(results)

    report = {
        "prediction_sha256": digest(predictions_path),
        "rank_sha256": {label: digest(path) for path, label in VIEWS},
        "groups": {},
    }
    for key, results in groups.items():
        current, reachable, ideal = map(list, zip(*results, strict=True))
        report["groups"][key] = {
            "n": len(results),
            "current": score.total(current),
            "reachable_gold_oracle": score.total(reachable),
            "all_gold_oracle": score.total(ideal),
            "groundable_correct": sum(a["a"] > 0 and not a["grounded"] and b["grounded"]
                                      for a, b in zip(current, reachable, strict=True)),
        }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    print(report["groups"]["all"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.predictions, args.output)

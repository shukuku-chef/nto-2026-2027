"""Apply a frozen experiment's changes to a newer archive and score the result."""

import argparse
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq

from check_first_report import DATA, digest, evaluate, interval, read, score, submission


def run(before, origin, challenger, output, *, preserve_existing=False, prefer_answer_changes=False):
    posts = pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date"])
    dates = {str(pid): str(day)[:10] for pid, day in zip(posts["post_id"].to_pylist(), posts["date"].to_pylist())}
    post_ids = set(map(int, dates))
    groups = read(DATA / "train_groups.csv")
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    for part, previous_path, origin_path, candidate_path in zip(("train", "test"), before, origin, challenger, strict=True):
        original, candidate, latest = [read(path) for path in (origin_path, candidate_path, previous_path)]
        question_path = DATA / f"{part}.csv"
        questions = read(question_path)
        assert list(questions) == list(latest) == list(original) == list(candidate)
        if part == "test":
            assert list(questions) == list(read(DATA / "sample_submission.csv"))
        delta = {key: row for key, row in candidate.items() if row != original[key]}
        collisions = {k for k in delta if original[k] != latest[k] and latest[k] != candidate[k]}
        answer_priority = {k for k in collisions if prefer_answer_changes
                           and original[k]["answer"] == latest[k]["answer"]
                           and candidate[k]["answer"] != latest[k]["answer"]}
        collisions -= answer_priority
        assert preserve_existing or not collisions, f"Overlapping changes: {sorted(collisions)}"
        result = latest | {key: row for key, row in delta.items() if key not in collisions}
        assert not submission.validate_rows(result.values(), questions.values(), post_ids)
        assert all(dates[p] <= questions[k]["asked_at"] for k, row in result.items() for p in row["evidence"].split())
        path = output / f"{part}.csv"
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, ["qid", "answer", "evidence"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(result.values())
        parsed = submission.read_csv(path, ["qid", "answer", "evidence"], exact=True)
        assert not submission.validate_rows(parsed, questions.values(), post_ids)
        changed = [key for key, row in result.items() if row != latest[key]]
        item = {
            "changed": len(changed),
            "answer_changed": sum(latest[k]["answer"] != result[k]["answer"] for k in changed),
            "source_changed": sum(latest[k]["evidence"] != result[k]["evidence"] for k in changed),
            "sha256": digest(path),
            "inputs": {name: {"path": str(path), "sha256": digest(path)} for name, path in
                       (("latest", previous_path), ("frozen", origin_path), ("challenger", candidate_path))},
        }
        if preserve_existing:
            item["preserved_overlaps"] = len(collisions)
        if prefer_answer_changes:
            item["answer_changes_over_citation_overlaps"] = len(answer_priority)
        if part == "train":
            old, new = evaluate(latest), evaluate(result)
            item.update(
                before=score.total(list(old.values())),
                after=score.total(list(new.values())),
                paired_group_ci=interval(old, new, groups),
                groups=len({groups[k]["group"] for k in changed}),
            )
            item["changes"] = [
                dict(qid=k, group=groups[k]["group"], before=old[k]["answer"], after=new[k]["answer"],
                     correct=new[k]["a"] > 0, grounded=new[k]["grounded"], difference=new[k]["s"] - old[k]["s"])
                for k in changed
            ]
        report[part] = item
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["train"]["before"], report["train"]["after"], report["train"]["changed"], report["test"]["changed"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--before", type=Path, nargs=2, required=True, metavar=("TRAIN", "TEST"))
    cli.add_argument("--origin", type=Path, nargs=2, required=True, metavar=("TRAIN", "TEST"))
    cli.add_argument("--challenger", type=Path, nargs=2, required=True, metavar=("TRAIN", "TEST"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--preserve-existing", action="store_true", help="Keep newer rows when experiments overlap")
    cli.add_argument("--prefer-answer-changes", action="store_true",
                     help="Permit a new answer to supersede a newer citation-only change")
    settings = cli.parse_args()
    run(settings.before, settings.origin, settings.challenger, settings.output,
        preserve_existing=settings.preserve_existing, prefer_answer_changes=settings.prefer_answer_changes)

"""Replay the private schedule experiments on the latest dated archive."""

import argparse
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq

from check_first_report import DATA, HERE, digest, evaluate, interval, read, score, submission

ARCHIVE = HERE / "first-report-claim"
NAMED_DAY = HERE / "first-named-day"


def run(source):
    raw = json.loads((source / "metrics.json").read_text())
    assert digest(source / "candidates.json") == raw["candidates_sha256"]
    named = json.loads((NAMED_DAY / "named-day.json").read_text())
    hashes = dict(line.split()[::-1] for line in (NAMED_DAY / "SHA256SUMS").read_text().splitlines())
    assert digest(NAMED_DAY / "named-day.json") == hashes["named-day.json"]
    posts = pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date"])
    dates = {str(pid): str(day)[:10] for pid, day in zip(posts["post_id"].to_pylist(), posts["date"].to_pylist())}
    post_ids = set(map(int, dates))
    groups = read(DATA / "train_groups.csv")
    comparison = {}
    for part in ("train", "test"):
        questions = read(DATA / f"{part}.csv")
        current = read(ARCHIVE / f"current-distinct-prior-source-{part}.csv")
        origin_path = source / f"archive-{part}.csv"
        assert digest(origin_path) == raw["arms"]["archive"]["files"][part]["sha256"]
        origins = read(origin_path)
        assert list(questions) == list(current) == list(origins)
        if part == "test":
            assert list(questions) == list(read(DATA / "sample_submission.csv"))
        day_updates = {}
        for key, row in named[part]["rows"].items():
            matches = row["arms"]["cited"]["candidates"]
            if matches:
                first = matches[0]
                day, pid = first["publication"], str(first["pid"])
                assert dates[pid] == day <= questions[key]["asked_at"]
                day_updates[key] = dict(qid=key, answer=day, evidence=pid)
        baseline = evaluate(current) if part == "train" else None
        for arm, metrics in raw["arms"].items():
            if arm == "archive":
                continue
            path = source / f"{arm}-{part}.csv"
            assert digest(path) == metrics["files"][part]["sha256"]
            alternative = read(path)
            assert list(alternative) == list(current)
            status_updates = {k: row for k, row in alternative.items() if row != origins[k]}
            assert len(status_updates) == metrics["files"][part]["changed"]
            assert not (status_updates.keys() & day_updates.keys())
            result = current | day_updates | status_updates
            assert not submission.validate_rows(result.values(), questions.values(), post_ids)
            assert all(dates[pid] <= questions[k]["asked_at"] for k, row in result.items()
                       for pid in row["evidence"].split())
            output = source / f"replayed-{arm}-{part}.csv"
            with output.open("w", newline="") as file:
                writer = csv.DictWriter(file, ["qid", "answer", "evidence"], lineterminator="\n")
                writer.writeheader()
                writer.writerows(result.values())
            report = comparison.setdefault(arm, {})
            report[part] = dict(named_day=len(day_updates), status=len(status_updates), sha256=digest(output))
            if part == "train":
                new = evaluate(result)
                assert baseline is not None
                report.update(before=score.total(list(baseline.values())), after=score.total(list(new.values())),
                              paired_group_ci=interval(baseline, new, groups),
                              status_groups=len({groups[key]["group"] for key in status_updates}))
    (source / "replay-comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print(json.dumps({arm: {"before": m["before"], "after": m["after"], "test_status": m["test"]["status"]}
                      for arm, m in comparison.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    run(parser.parse_args().source)

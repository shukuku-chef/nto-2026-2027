"""Replay the comparison reader on top of the current grouped predictions."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import random
import sys


ROOT = Path(__file__).resolve().parents[2]
FIELDS = ("qid", "answer", "evidence")


def read(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {row["qid"]: row for row in rows}
    assert len(result) == len(rows)
    return result


def score_pair(old_path, new_path):
    data = ROOT / "data"
    sys.path.insert(0, str(data))
    import score

    gold = [str(data / "train.csv")]
    before, initial = score.run(str(old_path), gold=gold)
    after, revised = score.run(str(new_path), gold=gold)
    groups = read(data / "train_groups.csv")
    totals = defaultdict(lambda: [0., 0.])
    for old, new in zip(before, after, strict=True):
        assert old["qid"] == new["qid"]
        row = totals[groups[old["qid"]]["group"]]
        row[0] += old["w"] * (new["s"] - old["s"])
        row[1] += old["w"]
    rng = random.Random(3754)
    cells = list(totals.values())
    deltas = []
    for _ in range(1200):
        sample = rng.choices(cells, k=len(cells))
        deltas.append(100 * sum(delta for delta, _ in sample) / sum(weight for _, weight in sample))
    deltas.sort()
    return dict(before=initial["S"], after=revised["S"], paired_story_ci=[deltas[30], deltas[1169]])


def replay(comparison):
    data = ROOT / "data"
    historical = ROOT / "generator" / "fresh"
    current = (ROOT / "generator" / "independent" / "utility-typed-witnesses"
               / "utility-typed-witnesses")
    destination = comparison / "answer-overlay"
    destination.mkdir(exist_ok=True)
    stats = {}

    for part, suffix in (("train", "-oof"), ("test", "")):
        base_path = historical / f"pool-followup{suffix}.csv"
        seed_path = current / f"guarded-{part}.csv"
        proposed_path = comparison / f"direct-{part}.csv"
        base, seed, proposed = [read(path) for path in (base_path, seed_path, proposed_path)]
        questions = read(data / f"{part}.csv")
        expected = read(data / "sample_submission.csv") if part == "test" else questions
        assert list(base) == list(seed) == list(proposed) == list(expected)
        changes = {qid: candidate for qid, candidate in proposed.items()
                   if candidate["answer"] != base[qid]["answer"]}
        assert all(seed[qid] == base[qid] and questions[qid]["answer_format"] == "choice"
                   for qid in changes)
        merged = seed | changes
        out = destination / f"{part}.csv"
        with out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(merged.values())
        stats[part] = dict(changes=len(changes), sha256=sha256(out.read_bytes()).hexdigest(),
                           sources={str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path):
                                    sha256(path.read_bytes()).hexdigest()
                                    for path in (seed_path, base_path, proposed_path)})

    stats.update(score_pair(current / "guarded-train.csv", destination / "train.csv"))
    (destination / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats["before"], stats["after"], stats["paired_story_ci"])


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("comparison", type=Path)
    replay(parser.parse_args().comparison.resolve())

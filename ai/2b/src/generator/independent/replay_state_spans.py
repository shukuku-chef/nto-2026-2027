"""Replay only affirmative predictions that use a pair of state observations."""

import csv
from hashlib import sha256
import json

from replay_choice_comparison import FIELDS, ROOT, read, score_pair


def replay():
    data = ROOT / "data"
    work = ROOT / "generator" / "independent"
    current = work / "event-date-deadline" / "event-date-deadline" / "deadline-overlay"
    experiment = work / "asof-state-spans" / "asof-state-spans"
    destination = experiment / "interval-overlay"
    destination.mkdir(exist_ok=True)
    stats = {"assessment": "Retrospective rule prompted by errors on the same labeled train corpus."}
    candidates = json.loads((experiment / "candidates.json").read_bytes())

    for part, suffix in (("train", "-oof"), ("test", "")):
        base_path = ROOT / "generator" / "fresh" / f"pool-followup{suffix}.csv"
        seed_path = current / f"{part}.csv"
        proposed_path = experiment / f"interval-{part}.csv"
        inputs = [seed_path, base_path, proposed_path]
        seed, base, proposed = [read(path) for path in inputs]
        questions = read(data / f"{part}.csv")
        order = read(data / "sample_submission.csv") if part == "test" else questions
        assert list(seed) == list(base) == list(proposed) == list(order)
        changed = {}
        for qid, row in proposed.items():
            if row["answer"] == base[qid]["answer"]:
                continue
            assert row["answer"] == "yes" and questions[qid]["answer_format"] == "yesno"
            proof = candidates[qid]["interval"][1]
            assert len(set(proof)) == 2 and list(map(int,row["evidence"].split()[:2])) == proof
            assert seed[qid] == base[qid]
            changed[qid] = row

        out = destination / f"{part}.csv"
        with out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows((seed | changed).values())
        stats[part] = dict(changes=len(changed),sha256=sha256(out.read_bytes()).hexdigest(),
                           sources={str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
                                    for path in inputs})

    stats.update(score_pair(current / "train.csv", destination / "train.csv"))
    (destination / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats["before"], stats["after"], stats["paired_story_ci"])


if __name__ == "__main__":
    replay()

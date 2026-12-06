"""Replay only the effect of admitting a dated long-term deadline."""

import csv
from datetime import date
from hashlib import sha256
import json

from replay_choice_comparison import FIELDS, ROOT, read, score_pair


def replay():
    data = ROOT / "data"
    work = ROOT / "generator" / "independent"
    current = work / "choice-comparison-roles" / "choice-comparison-roles" / "answer-overlay"
    experiment = work / "event-date-deadline" / "event-date-deadline"
    destination = experiment / "deadline-overlay"
    destination.mkdir(exist_ok=True)
    stats = {"assessment": "Retrospective rule prompted by an error on the same labeled train corpus."}

    for part in ("train", "test"):
        seed_path = current / f"{part}.csv"
        control_path = experiment / f"adapted_control-{part}.csv"
        proposal_path = experiment / f"deadline_adapted-{part}.csv"
        inputs = [seed_path, control_path, proposal_path]
        seed, control, proposal = [read(path) for path in inputs]
        questions = read(data / f"{part}.csv")
        order = read(data / "sample_submission.csv") if part == "test" else questions
        assert list(seed) == list(control) == list(proposal) == list(order)
        changed = {}
        for qid, row in proposal.items():
            if row["answer"] == control[qid]["answer"]:
                continue
            question = questions[qid]
            assert question["answer_format"] == "date"
            delta = date.fromisoformat(row["answer"]) - date.fromisoformat(question["asked_at"])
            assert delta.days > 370 and row["evidence"]
            if row != seed[qid]:
                changed[qid] = row

        out = destination / f"{part}.csv"
        with out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows((seed | changed).values())
        stats[part] = dict(changes=len(changed), sha256=sha256(out.read_bytes()).hexdigest(),
                           sources={str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest()
                                    for path in inputs})

    stats.update(score_pair(current / "train.csv", destination / "train.csv"))
    (destination / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats["before"], stats["after"], stats["paired_story_ci"])


if __name__ == "__main__":
    replay()

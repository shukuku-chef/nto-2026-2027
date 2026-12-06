"""Replay the released road-access rule with its event witnesses."""

import csv
from hashlib import sha256
import json

from replay_choice_comparison import FIELDS, ROOT, read, score_pair


def replay():
    work = ROOT / "generator" / "independent"
    seed = work / "mean-activity-search" / "results" / "mean-activity" / "arithmetic-overlay"
    trial = work / "road-access"
    out = trial / "road-overlay"
    out.mkdir(exist_ok=True)
    for line in (trial / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        assert sha256((trial / name).read_bytes()).hexdigest() == expected

    bank = json.loads((trial / "road-access-bank.json").read_bytes())
    stats = {"assessment": "Retrospective rule prompted by the same labeled train corpus."}
    for part in ("train", "test"):
        previous = seed / f"{part}.csv"
        predicted = trial / f"road-access-{part}.csv"
        rows, trial_rows = map(read, (previous, predicted))
        questions = read(ROOT / "data" / f"{part}.csv")
        order = read(ROOT / "data" / "sample_submission.csv") if part == "test" else questions
        assert list(rows) == list(trial_rows) == list(order)
        changed = 0
        for qid, row in rows.items():
            options = bank.get(qid, [])
            if not options or row["answer"] == "promised":
                continue
            best = options[0]
            if best["answer"] != "promised" or "only_plan" not in best["kind"]:
                continue
            proof = list(map(str,best["evidence"]))
            chosen = trial_rows[qid]
            if chosen["answer"] != "promised" or chosen["evidence"].split()[:len(proof)] != proof:
                continue
            assert questions[qid]["answer_format"] == "date" and len(set(proof)) == 2
            rows[qid] = dict(row, answer="promised", evidence=" ".join(proof))
            changed += 1
        path = out / f"{part}.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows.values())
        stats[part] = dict(changes=changed, sha256=sha256(path.read_bytes()).hexdigest(),
                           sources={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                                    for p in (previous, predicted, trial / "road-access-bank.json")})
    stats.update(score_pair(seed / "train.csv", out / "train.csv"))
    (out / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats["before"], stats["after"], stats["paired_story_ci"])


if __name__ == "__main__":
    replay()

"""Replay the two-stage concert date reader on grouped predictions."""

import csv
from hashlib import sha256
import json

from replay_choice_comparison import FIELDS, ROOT, read, score_pair


def replay():
    work = ROOT / "generator" / "independent"
    seed = work / "road-access" / "road-overlay"
    trial = work / "date-ticket-transfer" / "adjacent"
    destination = trial / "date-overlay"
    destination.mkdir(exist_ok=True)
    manifest = json.loads((trial / "manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        assert sha256((trial / name).read_bytes()).hexdigest() == expected

    bank = json.loads((trial / "candidates.json").read_bytes())
    stats = {"assessment": "Retrospective rule prompted by the same labeled train corpus."}
    for part in ("train", "test"):
        previous, direct = seed / f"{part}.csv", trial / f"{part}.csv"
        rows, proposed = map(read, (previous, direct))
        questions = read(ROOT / "data" / f"{part}.csv")
        order = read(ROOT / "data" / "sample_submission.csv") if part == "test" else questions
        assert list(rows) == list(proposed) == list(order)
        candidates=rows.keys() & bank.keys()
        assert len(candidates) == manifest["candidate_rows"][part]
        changed = 0
        for qid in candidates:
            answer=bank[qid]["answer"]
            refs=bank[qid]["evidence"]
            assert questions[qid]["answer_format"] == "date" and 0 < len(set(refs)) == len(refs) <= 5
            row=dict(qid=qid,answer=answer,evidence=" ".join(map(str,refs)))
            assert row == proposed[qid]
            changed += row != rows[qid]
            rows[qid]=row
        output = destination / f"{part}.csv"
        with output.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows.values())
        stats[part] = dict(changes=changed, sha256=sha256(output.read_bytes()).hexdigest(),
                           sources={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                                    for p in (previous,direct,trial / "candidates.json")})
    stats.update(score_pair(seed / "train.csv", destination / "train.csv"))
    (destination / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats["before"], stats["after"], stats["paired_story_ci"])


if __name__ == "__main__":
    replay()

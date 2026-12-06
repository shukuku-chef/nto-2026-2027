"""Replay narrow status rules on top of grouped predictions."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
import json

from replay_choice_comparison import FIELDS, ROOT, read, score_pair


def replay(seed, trial, arm, answer, directory, answer_format="status"):
    out = trial / directory
    out.mkdir(exist_ok=True)
    report = json.loads((trial / "metrics.json").read_text())
    bank = (trial / "candidates.json").read_bytes()
    bank_digest = sha256(bank).hexdigest()
    experimental_hashes = report.get("hashes")
    assert bank_digest == (experimental_hashes["candidates"] if experimental_hashes else report["candidates_sha256"])
    candidates = json.loads(bank)
    stats = {"assessment": "Retrospective rule prompted by the same labeled train corpus.",
             "candidates_sha256": bank_digest}
    for part, suffix in (("train", "-oof"), ("test", "")):
        base = ROOT / "generator" / "fresh" / f"pool-followup{suffix}.csv"
        control = seed / f"{part}.csv"
        direct = trial / f"{arm}-{part}.csv"
        direct_digest = sha256(direct.read_bytes()).hexdigest()
        expected_digest = (experimental_hashes[direct.name] if experimental_hashes
                           else report["arms"][arm]["files"][part]["sha256"])
        assert direct_digest == expected_digest
        rows, archived, proposed = map(read, (control, base, direct))
        questions = read(ROOT / "data" / f"{part}.csv")
        order = read(ROOT / "data" / "sample_submission.csv") if part == "test" else questions
        assert list(rows) == list(archived) == list(proposed) == list(order)
        changed = 0
        for qid, row in proposed.items():
            if row["answer"] == archived[qid]["answer"]:
                continue
            assert questions[qid]["answer_format"] == answer_format
            assert rows[qid] == archived[qid]
            if answer is None:
                offers = candidates[qid][arm]
                if isinstance(offers,dict):
                    offers = offers["guarded"]
                label, _, pid, *_ = offers[0]
            else:
                _, label, refs = candidates[qid][arm][0]
                assert label == answer and refs == list(map(int,row["evidence"].split()))
                pid = refs[0]
            assert row["answer"] == str(label) and row["evidence"].split()[0] == str(pid)
            rows[qid] = dict(row, evidence=str(pid))
            changed += 1
        path = out / f"{part}.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows.values())
        stats[part] = dict(changes=changed, sha256=sha256(path.read_bytes()).hexdigest(),
                           sources={str(p.relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
                                    for p in (control, base, direct)})
    stats.update(score_pair(seed / "train.csv", out / "train.csv"))
    (out / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats["before"], stats["after"], stats["paired_story_ci"])


if __name__ == "__main__":
    parser = ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--geographic", action="store_true")
    options.add_argument("--outcomes", action="store_true")
    options.add_argument("--mean", action="store_true")
    options.add_argument("--adapted-mean", action="store_true")
    args = parser.parse_args()
    work = ROOT / "generator" / "independent"
    ticket_trial = work / "status-dated-descriptors" / "status-dated-descriptors"
    geo_trial = work / "status-geographic-context" / "status-geographic-context"
    outcome_trial = work / "status-asserted-outcomes" / "status-asserted-outcomes"
    if args.adapted_mean:
        seed = outcome_trial / "outcome-overlay"
        trial = work / "mean-activity-search" / "results" / "mean-activity"
        replay(seed, trial, "adapted", None, "arithmetic-overlay", answer_format="number")
    elif args.mean:
        seed = outcome_trial / "outcome-overlay"
        trial = work / "mean-event-scope" / "results" / "mean-event-scope"
        replay(seed, trial, "guarded", None, "arithmetic-overlay", answer_format="number")
    elif args.outcomes:
        seed = geo_trial / "geographic-overlay"
        replay(seed, outcome_trial, "outcome_retrieved", "done", "outcome-overlay")
    elif args.geographic:
        seed = ticket_trial / "ticket-overlay"
        replay(seed, geo_trial, "geographic_joined_bridge", "cancelled", "geographic-overlay")
    else:
        seed = work / "asof-state-spans" / "asof-state-spans" / "interval-overlay"
        replay(seed, ticket_trial, "ticket_in_season", "postponed", "ticket-overlay")

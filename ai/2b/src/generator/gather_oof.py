"""Verify story isolation and assemble predictions for all 800 training questions."""

import argparse
import csv
from hashlib import file_digest
import io
import json
from pathlib import Path
import sys
import zipfile


DATA = Path(__file__).resolve().parents[1] / "data"
sys.path.insert(0, str(DATA))
import score
import submission


FIELDS = ("qid", "answer", "evidence")


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def by_id(rows, source):
    indexed = {row["qid"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError(f"{source} has duplicate question ids")
    return indexed


def archive_rows(bundle, name):
    payload = bundle.read(f"reference/2b/data/{name}").decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(payload), strict=True)
    if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames) or "qid" not in reader.fieldnames:
        raise ValueError(f"{bundle.filename} has invalid headers in {name}")
    rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"{bundle.filename} has malformed rows in {name}")
    return by_id(rows, f"{bundle.filename}/{name}")


def read_fold(prediction, archive, official, groups):
    with zipfile.ZipFile(archive) as bundle:
        fit = archive_rows(bundle, "train.csv")
        held = archive_rows(bundle, "test.csv")
    if len(fit) != 600 or len(held) != 200 or set(fit) & set(held) or set(fit) | set(held) != set(official):
        raise ValueError(f"{archive} does not contain a complete 600/200 split")
    if any("answer" in row or "evidence" in row for row in held.values()):
        raise ValueError(f"{archive} exposes answers or evidence in its held questions")
    for subset in (fit, held):
        for key, row in subset.items():
            if any(row.get(field) != official[key].get(field) for field in
                   ("question", "answer_format", "asked_at", "unit", "options")):
                raise ValueError(f"{archive} differs from the official question {key}")
    if any(row["answer"] != official[key]["answer"] or row["evidence"] != official[key]["evidence"]
           for key, row in fit.items()):
        raise ValueError(f"{archive} contains modified training labels")
    fit_groups = {groups[k]["group"] for k in fit}
    held_groups = {groups[k]["group"] for k in held}
    if fit_groups & held_groups:
        raise ValueError(f"{archive} repeats a story across training and evaluation")
    predictions = by_id(submission.read_csv(prediction, FIELDS, exact=True), prediction)
    if set(predictions) != set(held):
        raise ValueError(f"{prediction} does not predict exactly the archived held questions")
    return predictions, held_groups


def verify_sources(predictions, questions, corpus):
    import pyarrow.parquet as pq

    data = pq.read_table(corpus, columns=["post_id", "date"]).to_pydict()
    dates = {key: str(day) for key, day in zip(data["post_id"], data["date"])}
    problems = submission.validate_rows(list(predictions.values()), list(questions.values()), set(dates))
    if problems:
        raise ValueError("Submission validation failed: " + json.dumps(problems[:5], ensure_ascii=False))
    for key, pred in predictions.items():
        sources = list(map(int, pred["evidence"].split()))
        if len(set(sources)) != len(sources):
            raise ValueError(f"{key} repeats an evidence source")
        if any(dates[pid] > questions[key]["asked_at"] for pid in sources):
            raise ValueError(f"{key} cites a publication after its question date")


def run(args):
    official = by_id(submission.read_csv(args.train, ("qid", "question", "answer_format", "asked_at",
                                                      "unit", "options", "answer", "evidence")), args.train)
    groups = by_id(submission.read_csv(args.groups, ("qid", "group")), args.groups)
    if len(official) != 800 or set(groups) != set(official):
        raise ValueError("Expected 800 official questions with one story assignment each")
    predictions = {}
    seen_groups = set()
    history = []
    for prediction, archive in args.fold:
        fold, story_groups = read_fold(prediction, archive, official, groups)
        if set(fold)&set(predictions) or story_groups&seen_groups:
            raise ValueError(f"{archive} repeats a question or story from an earlier held fold")
        predictions.update(fold)
        seen_groups.update(story_groups)
        history.append(dict(prediction=str(prediction), archive=str(archive),
                            prediction_sha256=digest(prediction), archive_sha256=digest(archive),
                            questions=len(fold), stories=len(story_groups)))
    questions = {key: row for key, row in official.items() if key in predictions}
    verify_sources(predictions, questions, args.corpus)
    complete = set(predictions) == set(official)
    if not complete and not args.audit_only:
        raise ValueError(f"Only {len(predictions)} of 800 questions are covered")

    gold = {item["id"]: item for item in score.load_gold([str(args.train)])}
    graded = []
    for key in questions:
        pred = predictions[key]
        result = score.score_item(gold[key], dict(answer=pred["answer"], evidence=pred["evidence"].split()))
        result["story"] = groups[key]["group"]
        graded.append(result)
    result = dict(complete_800_questions=complete, questions=len(questions), stories=len(seen_groups),
                  folds=history, metrics=score.summarize(graded, boot=2000, seed=42))
    if not args.audit_only:
        args.output.mkdir(parents=True, exist_ok=True)
        combined = args.output / "oof.csv"
        with combined.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, FIELDS)
            writer.writeheader()
            writer.writerows(predictions[key] for key in official)
        result["oof_sha256"] = digest(combined)
        (args.output / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", nargs=2, action="append", required=True, type=Path,
                        metavar=("PREDICTIONS", "ISOLATED_ARCHIVE"))
    parser.add_argument("--audit-only", action="store_true", help="Verify available folds without writing a complete result")
    parser.add_argument("--output", type=Path, default=Path("isolated-full-oof"))
    parser.add_argument("--train", type=Path, default=DATA/"train.csv")
    parser.add_argument("--groups", type=Path, default=DATA/"train_groups.csv")
    parser.add_argument("--corpus", type=Path, default=DATA/"corpus.parquet")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

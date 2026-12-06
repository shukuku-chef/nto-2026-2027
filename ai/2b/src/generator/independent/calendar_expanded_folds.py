"""Compare calendar interval readers on the four independent retrieval folds."""

import argparse
from datetime import date
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from calendar_pair_rank import labels, pairs, predict, read, SEED, train_ranker
from isolated_calendar_pairs import UNITS


def published_only(text, published):
    yield published, 0, 0


def summarize(grades):
    weight = sum(row["w"] for row in grades)
    return dict(n=len(grades), weighted_raw=100*sum(r["w"]*r["s"] for r in grades)/weight,
                correct=sum(row["a"] > 0 for row in grades),
                grounded_correct=sum(row["a"] > 0 and row["grounded"] for row in grades))


def run(data, helpers, rankings, output):
    sys.path[:0] = [str(data), str(helpers)]
    import score
    from quantities import dates
    from compact_pointer import events

    questions = read(data/"train.csv")
    groups = read(data/"train_groups.csv")["group"]
    posts = pd.read_parquet(data/"corpus.parquet", columns=["post_id", "date", "text"]).set_index("post_id")
    times = {key: date.fromisoformat(str(value)) for key,value in posts.date.items()}
    gold = {item["id"]:item for item in score.load_gold([str(data/"train.csv")])}
    public = ["question", "asked_at", "answer_format", "unit", "options"]
    variants = [(f"{name}-{cap}",cap,extract) for name,extract in (("publication",published_only),("event",dates))
                for cap in (24,64)]
    rows_by_variant = {name:[] for name,_,_ in variants}
    records = {name:[] for name,_,_ in variants}
    coverage = {name:[] for name,_,_ in variants}
    fold_reports = {}
    seen = set()
    seen_stories = set()
    torch.set_num_threads(2)

    for fold in range(4):
        root = rankings/f"fold-{fold}"
        held = read(root/"held-questions.csv")
        fit = questions.drop(index=held.index)
        stories = set(groups.loc[held.index])
        assert len(held)==200 and len(fit)==600 and set(held.columns)==set(public)
        assert held[public].equals(questions.loc[held.index,public])
        assert stories.isdisjoint(groups.loc[fit.index]) and seen_stories.isdisjoint(stories)
        assert seen.isdisjoint(held.index)
        seen_stories.update(stories)
        seen.update(held.index)
        ranked_fit = json.loads((root/"train-context-ranks.json").read_text())
        ranked_held = json.loads((root/"context-ranks.json").read_text())["cover-all"]
        assert set(ranked_fit)==set(fit.index) and set(ranked_held)==set(held.index)
        ranked = {**ranked_fit, **ranked_held}
        scopes = {}
        for row in questions[public].itertuples():
            unit = UNITS.get(row.unit.lower().strip())
            if row.answer_format == "number" and unit:
                scopes[row.Index] = row._replace(unit=unit)
        fit_keys = [key for key in fit.index if key in scopes]
        held_keys = [key for key in held.index if key in scopes]
        fold_reports[fold] = {}

        for name, cap, extract in variants:
            packets = {key:pairs(row, ranked[key][:cap], posts, times, (extract,events)) for key,row in scopes.items()}
            targets = {key:target for key in fit_keys if (target:=labels(packets[key],gold[key],score)) is not None}
            weights = {key:float(np.sqrt(gold[key]["_w"])) for key in targets}
            assert targets, (fold,name)
            model = train_ranker(fit_keys, packets, targets, weights, SEED+fold)
            predictions = {}
            for key in held_keys:
                choice = predict(model, packets[key], "skip")
                predictions[key] = choice[0] if choice else dict(answer="skip",evidence=[])
                pred = predictions[key]
                assert all(pid in ranked_held[key][:cap] for pid in pred["evidence"])
                records[name].append(dict(qid=key,answer=pred["answer"],evidence=" ".join(map(str,pred["evidence"]))))

            grades = [score.score_item(gold[key], pred) for key,pred in predictions.items()]
            correct_options = [labels(packets[key],gold[key],score) for key in held_keys]
            found = sum(target is not None for target in correct_options)
            found_grounded = sum(bool(np.any(target >= .35)) for target in correct_options if target is not None)
            rows_by_variant[name].extend(grades)
            coverage[name].append((found,found_grounded))
            fold_reports[fold][name] = dict(**summarize(grades), training_questions=len(targets),
                                           candidate_answer=found, candidate_grounded=found_grounded)
        print("Calendar expansion fold",fold,fold_reports[fold],flush=True)

    assert seen==set(questions.index) and seen_stories==set(groups)
    output.mkdir(parents=True,exist_ok=True)
    report = {}
    for name in rows_by_variant:
        rows = rows_by_variant[name]
        report[name] = dict(**summarize(rows),
            medium_heavy=summarize([r for r in rows if r["level"] in ("medium","heavy")]),
            candidate_answer=sum(a for a,_ in coverage[name]),candidate_grounded=sum(b for _,b in coverage[name]))
        pd.DataFrame(records[name]).to_csv(output/f"{name}.csv",index=False)
    (output/"metrics.json").write_text(json.dumps(dict(folds=fold_reports,variants=report),indent=2)+"\n")
    print("Calendar variants",report,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("helpers",type=Path)
    parser.add_argument("rankings",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    run(args.data,args.helpers,args.rankings,args.output)

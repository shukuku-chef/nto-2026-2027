"""Measure separate answer and citation ceilings with frozen held-out candidates."""

from collections import defaultdict
from datetime import date
from hashlib import sha256
import io
from itertools import zip_longest
import json
from pathlib import Path
import sys
import zipfile

import pandas as pd

from isolated_program_selection import INPUT, programs, read
from isolated_reader_vote import FILES


OUT = Path("/kaggle/working/isolated-joint-frontier")
NUMERIC_READERS = ("grounded-support", "timeline", "quantities", "clauses", "program")


def assess(pool, gold, score):
    baseline, whole, coupled, cited, answered, rich = {}, {}, {}, {}, {}, {}
    for key, guess in gold.items():
        variants = pool[key]
        labels = variants["reader_answers"]
        refs = set(variants["sources"])
        relevant = [pid for pid in guess["_G"] if pid in refs][:5]
        all_gold_refs = guess["_G"][:5]
        source_attainable = dict(answer=guess["answer"], evidence=relevant)
        exact = set(variants["formulas"]) | set(variants["literal_dates"]) | set(labels)
        # A wrong answer can still earn citation credit, and skip has a fixed score.
        eligible = {"skip", *labels}
        enriched = {"skip", *exact}
        def exact_case(values, available_refs):
            return max((score.score_item(guess, dict(answer=a, evidence=available_refs if a != "skip" else []))
                        for a in values), key=lambda x:x["s"])
        baseline[key] = score.score_item(guess, variants["shadow"])
        whole[key] = max((score.score_item(guess, dict(answer=a, evidence=p))
                          for a, p in variants["reader_pairs"]), key=lambda x:x["s"])
        coupled[key] = exact_case(eligible, relevant)
        cited[key] = exact_case(enriched, all_gold_refs)
        answered[key] = score.score_item(guess, source_attainable)
        rich[key] = exact_case(enriched, relevant)
    return {"shadow": baseline, "whole_reader": whole, "reader_answers_combined_sources": coupled,
            "enriched_answers_combined_sources": rich, "enriched_answers_perfect_sources": cited,
            "perfect_answers_combined_sources": answered}


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    sys.path[:0] = [str(data), str(next(INPUT.rglob("quantities.py")).parent)]
    import score
    from quantities import candidates, dates, words

    with zipfile.ZipFile(next(INPUT.rglob("isolated-readers.zip"))) as bundle:
        fit_bytes, public_bytes = [bundle.read("reference/2b/data/" + p) for p in ("train.csv","test.csv")]
        train, held = read(io.BytesIO(fit_bytes)), read(io.BytesIO(public_bytes))
        outputs = {name:read(io.BytesIO(bundle.read(name))) for name, _ in FILES}
    groups = read(data / "train_groups.csv")["group"]
    assert len(train) == 600 and len(held) == 200 and "answer" not in held.columns
    assert set(groups.loc[train.index]).isdisjoint(groups.loc[held.index])
    assert all(set(table.index) == set(held.index) for table in outputs.values())
    shadow = read(next(INPUT.rglob("shadow-trained.csv"))).loc[held.index]
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id","date","text"]).set_index("post_id")
    times = {key:date.fromisoformat(str(dat)) for key,dat in posts.date.items()}
    bodies = posts.text.to_dict()
    pool = {}
    for row in held.itertuples():
        key = row.Index
        deadline = date.fromisoformat(row.asked_at)
        def answer_record(frame):
            return frame.at[key,"answer"], [int(p) for p in frame.at[key,"evidence"].split()
                                            if times[int(p)] <= deadline]
        before, proof = answer_record(shadow)
        predictions = [answer_record(frame) for frame in outputs.values()]
        readers = list(dict.fromkeys([a for a,_ in [*predictions,(before,proof)]]))
        sources = list(dict.fromkeys(p for _, evidence in [*predictions,(before,proof)] for p in evidence))
        formulas = {}
        literal = set()
        if row.answer_format == "number":
            input_rows = [answer_record(outputs[f"reference/2b/overnight/{name}.csv"]) for name in NUMERIC_READERS]
            consumed = dict.fromkeys(p for round_ in zip_longest(*(refs for _, refs in input_rows))
                                     for p in round_ if p is not None)
            hints = [score.norm(a, "number") for a, _ in input_rows]
            bank = programs(row, list(consumed)[:16], bodies, times, candidates, words, score, hints)
            for formula in bank:
                formulas.setdefault(formula.prediction["answer"], set()).update(formula.sources)
        if row.answer_format == "date":
            for p in sources:
                for calendar, _, kind in dates(bodies[p].lower(), times[p]):
                    if kind <= 3 and calendar <= deadline:
                        literal.add(calendar.isoformat())
        pool[key] = dict(shadow=dict(answer=before,evidence=proof), reader_answers=readers,
                         reader_pairs=[(before,proof),*predictions], sources=sources,
                         formulas={a:sorted(p) for a,p in formulas.items()}, literal_dates=sorted(literal))
    frozen = OUT / "pools.json"
    frozen.write_text(json.dumps(pool, ensure_ascii=False, sort_keys=True) + "\n")
    digest = sha256(frozen.read_bytes()).hexdigest()

    gold = {item["id"]: item for item in score.load_gold([str(data / "train.csv")]) if item["id"] in held.index}
    variants = assess(pool, gold, score)
    metrics = {}
    for label, rows in variants.items():
        result = score.total(list(rows.values()))
        per_format = defaultdict(list)
        for key, value in rows.items():
            per_format[gold[key]["answer_format"]].append(value)
        metrics[label] = dict(S=result, correct=sum(x["a"] > 0 for x in rows.values()),
            formats={fmt: dict(S=score.total(items), correct=sum(row["a"] > 0 for row in items), n=len(items))
                     for fmt, items in per_format.items()})
    (OUT / "metrics.json").write_text(json.dumps(dict(pools_sha256=digest, held=len(held), variants=metrics), indent=2) + "\n")
    print({name: round(values["S"], 4) for name, values in metrics.items()}, flush=True)


if __name__ == "__main__":
    run()

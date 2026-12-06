"""Compare two decoding settings on a small, predeclared numeric holdout sample."""

import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path
import random
import sys

import pandas as pd

from calendar_slots import api
from isolated_structured_reader import (CONSTRAINED_POINTER_PROTOCOL, POINTER_PROTOCOL, constrained_pointer_answer,
    expected_operation, interval_operation, numeric_grammar, packed_excerpt, pointer_sources, prompt_for, read)


def sample_questions(questions, groups):
    rows = list(questions.loc[questions.answer_format=="number"].itertuples())
    random.Random(7559).shuffle(rows)
    chosen = []
    seen = set()
    targets = {"calendar":3,"arithmetic":3,"other":2}
    for row in rows:
        op = expected_operation(row.question)
        kind = "calendar" if op=="interval" or interval_operation(row.unit) else "arithmetic" if op else "other"
        group = groups.at[row.Index]
        if targets[kind] and group not in seen:
            targets[kind] -= 1
            seen.add(group)
            chosen.append((row,kind))
    if any(targets.values()):
        raise ValueError(f"Not enough distinct held stories for {targets}")
    return chosen


def summarize(trials, old, score, gold):
    modes = ("free","constrained")
    matched = [record for record in trials if all(not record["conditions"][name].get("error") for name in modes)]
    errors = {name:dict(Counter(rec["conditions"][name]["error"] for rec in trials
                               if rec["conditions"][name].get("error"))) for name in modes}
    scores = {}
    if matched:
        for name in ("shadow",*modes):
            grades = []
            for record in matched:
                key = record["qid"]
                guess = (old.at[key,"answer"],old.at[key,"evidence"]) if name=="shadow" else record["conditions"][name]["prediction"]
                answer,evidence = guess or ("skip","")
                grades.append(score.score_item(gold[key],dict(answer=answer,evidence=evidence.split())))
            scores[name] = dict(S=score.total(grades),correct=sum(row["a"]>0 for row in grades),
                                grounded=sum(row["a"]>0 and row["grounded"] for row in grades),
                                answered=sum(row["answer"]!="skip" for row in grades))
    return dict(questions=len(trials),paired_questions=len(matched),sources=16,request_errors=errors,variants=scores)


def run(data, helpers, fold, baseline, output):
    sys.path[:0] = [str(data),str(helpers)]
    import score
    from quantities import dates

    questions = read(fold/"held-questions.csv")
    groups = read(data/"train_groups.csv")["group"]
    ranks = json.loads((fold/"context-ranks.json").read_text())["cover-all"]
    assert len(questions)==200 and set(ranks)==set(questions.index) and "answer" not in questions.columns
    sample = sample_questions(questions,groups)
    pids = {row.Index:ranks[row.Index][:16] for row,_ in sample}
    print("Pilot qids",[(row.Index,kind) for row,kind in sample],flush=True)
    corpus = pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    old = read(baseline)
    output.mkdir(exist_ok=True,parents=True)
    trials = []
    with (output/"generations.jsonl").open("w") as log:
        for i,(row,kind) in enumerate(sample):
            docs = [(pid,date.fromisoformat(str(corpus.at[pid,"date"])),packed_excerpt(row,corpus.at[pid,"text"],pos))
                    for pos,pid in enumerate(pids[row.Index])]
            assert all(day<=date.fromisoformat(row.asked_at) for _,day,_ in docs)
            pointers = pointer_sources(docs,dates,row.unit)
            prompt = prompt_for(row,docs,pointers=pointers).replace(POINTER_PROTOCOL,CONSTRAINED_POINTER_PROTOCOL,1)
            common = dict(prompt=prompt,n_predict=72,temperature=0,seed=42,cache_prompt=True,
                          stop=["<|im_end|>"])
            configs = {"free":common,"constrained":dict(common,grammar=numeric_grammar(row,pointers,len(docs)))}
            row_result = dict(qid=row.Index,category=kind,candidates=pids[row.Index],conditions={})
            for name in (configs if i%2==0 else reversed(configs)):
                try:
                    raw = api("/completion",configs[name],timeout=900).get("content","")
                    pred,proof = constrained_pointer_answer(row,raw,docs,pointers,score)
                    row_result["conditions"][name] = dict(raw=raw,prediction=pred,proof=proof)
                except (OSError,ValueError) as error:
                    row_result["conditions"][name] = dict(error=type(error).__name__,prediction=None,proof=None)
                print("Pilot response",i+1,name,flush=True)
            log.write(json.dumps(row_result,ensure_ascii=False)+"\n")
            log.flush()
            trials.append(row_result)

    gold = {item["id"]:item for item in score.load_gold([str(data/"train.csv")])}
    report = summarize(trials,old,score,gold)
    (output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data","helpers","fold","baseline","output"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    run(args.data,args.helpers,args.fold,args.baseline,args.output)

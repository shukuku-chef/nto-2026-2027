"""Audit saved numeric proposals and replay a fixed question-intent filter."""

from collections import Counter
import json
from pathlib import Path
import sys

from isolated_reader_vote import pairwise_ci
from isolated_structured_reader import INPUT, expected_operation, extract, read


def audit():
    data = next(INPUT.rglob("qwen-nf4")).parent/"data"
    sys.path.insert(0,str(data))
    import score
    source = next(p.parent for p in INPUT.rglob("pointer.csv") if p.with_name("generations.jsonl").is_file())
    questions = read(source/"held-questions.csv")
    old, trial = [read(source/(name+".csv")) for name in ("shadow","pointer")]
    rows = [json.loads(line) for line in (source/"generations.jsonl").read_text().splitlines()]
    assert len(rows)==82 and {r["qid"] for r in rows}==set(questions.index[questions.answer_format=="number"])
    gold = {item["id"]:item for item in score.load_gold([str(data/"train.csv")]) if item["id"] in questions.index}
    groups = read(data/"train_groups.csv")["group"]
    checked = old.copy()
    counts = Counter()
    for entry in rows:
        key = entry["qid"]
        result = extract(entry["response"])
        guess = entry["prediction"]
        counts["parsed-proof" if guess else "failed-proof" if result else "no-json"] += 1
        if not guess:
            continue
        assert tuple(guess)==tuple(trial.loc[key])
        intent = expected_operation(questions.at[key,"question"])
        op = result.get("op")
        if intent and (op==intent or intent=="interval" and op in ("days","weeks","months","years")):
            checked.loc[key]=guess
    stats = dict(counts=dict(counts),variants={})
    baseline = None
    for name,pred in (("shadow",old),("pointer",trial),("explicit-intent",checked)):
        graded = {k:score.score_item(item,dict(answer=pred.at[k,"answer"],evidence=pred.at[k,"evidence"].split()))
                  for k,item in gold.items()}
        if baseline is None:
            baseline = graded
        stats["variants"][name] = dict(S=score.total(list(graded.values())),
            numeric_S=score.total([graded[row["qid"]] for row in rows]),
            paired_ci95=pairwise_ci(baseline,graded,groups),changes=int((pred!=old).any(axis=1).sum()))
    out = Path("/kaggle/working/pointer-result-audit")
    out.mkdir(exist_ok=True,parents=True)
    (out/"metrics.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(stats,flush=True)

if __name__=="__main__":
    audit()

"""Profile official training stories and attribute held-out score loss."""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def read(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def shape(text):
    text = re.sub(r"«[^»]+»", " ОБЪЕКТ ", text)
    text = re.sub(r"\d+(?:[.,:/-]\d+)*", " ЧИСЛО ", text)
    return " ".join(text.lower().replace("ё", "е").split())


def profile(data, predictions, destination):
    sys.path.insert(0, str(data))
    import score

    train, test = [read(data / f"{name}.csv") for name in ("train", "test")]
    groups = read(data / "train_groups.csv").group.loc[train.index]
    pred = read(predictions)
    assert pred.index.equals(train.index)
    articles = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date"]).set_index("post_id").date
    articles = pd.to_datetime(articles)
    items = score.load_gold([str(data / "train.csv")])
    records = []
    for item in items:
        k = item["id"]
        a = pred.at[k, "answer"]
        refs = pred.at[k, "evidence"].split()
        date = pd.Timestamp(item["asked_at"])
        true_refs = set(item["_G"])
        assert all(articles.at[p] <= date for p in true_refs | set(map(int, refs)))
        row = score.score_item(item, {"answer": a, "evidence": refs})
        correct = score.correct(score.norm(a, item["answer_format"])[0], score.norm(item["answer"], item["answer_format"])[0], item["answer_format"])
        ages = [(date - articles.at[p]).days for p in true_refs]
        # Three disjoint terms sum exactly to the gap from a perfect score.
        wrong = 0 if correct else .7 * (1 - row["a"])
        grounding = .7 * (1 - row["a"]) if correct else 0
        ap = .3 * (1 - row["e"])
        assert abs(1 - row["s"] - wrong - grounding - ap) < 1e-8
        records.append(dict(level=item["level"], fmt=item["answer_format"], group=groups.at[k],
                            w=row["w"], s=row["s"], correct=correct, hit=row["grounded"], sources=len(true_refs),
                            newest=min(ages, default=np.nan), span=max(ages)-min(ages) if ages else np.nan,
                            wrong=wrong, grounding=grounding, ap=ap))
    frame = pd.DataFrame(records)
    total_weight = frame.w.sum()
    def summarize(z):
        weight = z.w.to_numpy()
        def points(name):
            return round(float(100 * (z[name] * weight).sum() / total_weight), 4)
        wavg = lambda key: round(float(np.average(z[key], weights=weight) * 100), 3)
        return dict(n=len(z), stories=z.group.nunique(), weight_pct=round(100*weight.sum()/total_weight, 3),
                    S=wavg("s"), correct_pct=wavg("correct"), grounded_pct=wavg("hit"),
                    median_sources=float(z.sources.median()), median_newest_days=float(z.newest.median()) if z.newest.notna().any() else None,
                    median_span_days=float(z.span.median()) if z.span.notna().any() else None,
                    wrong_points=points("wrong"), grounding_points=points("grounding"), ap_points=points("ap"))
    by = {f"{level}/{fmt}": summarize(z) for (level,fmt),z in frame.groupby(["level","fmt"])}
    levels = {k:summarize(z) for k,z in frame.groupby("level")}
    labels = ([json.loads(s) for s in (data/"examples_gold.jsonl").read_text().splitlines() if s.strip()]
              if (data/"examples_gold.jsonl").is_file() else globals().get("EXAMPLE_METADATA", []))
    assert all(r["id"] in train.index for r in labels)
    annotated = pd.crosstab(pd.Series([r["type"] for r in labels]), pd.Series([r["level"] for r in labels]))
    shapes = set(train.question.map(shape))
    # Stability of the same question at different cutoffs inside a story.
    temporal = train.assign(story=groups).sort_values("asked_at").groupby(["story","question"])
    repetitions = dict(sequences=0,pairs=0,answer_changes=0,evidence_changes=0)
    for _,z in temporal:
        if len(z)<2:continue
        pairs=[(a,b) for a,b in zip(z.itertuples(),list(z.itertuples())[1:]) if a.asked_at<b.asked_at]
        repetitions["sequences"]+=bool(pairs)
        for a,b in pairs:
            repetitions["pairs"]+=1
            repetitions["answer_changes"]+=not score.correct(score.norm(a.answer,a.answer_format)[0],score.norm(b.answer,b.answer_format)[0], a.answer_format)
            repetitions["evidence_changes"]+=set(a.evidence.split())!=set(b.evidence.split())
    def composition(z):
        return {k:int(v) for k,v in z.answer_format.value_counts().items()}
    report=dict(total=summarize(frame),levels=levels,strata=by,corpus_posts=len(articles),
                corpus_period=[str(articles.min().date()),str(articles.max().date())],temporal=repetitions,
                train_formats=composition(train),test_formats=composition(test),
                exact_question_overlap=int(test.question.isin(set(train.question)).sum()),
                shape_overlap=int(test.question.map(shape).isin(shapes).sum()),
                annotated_types={str(k):{str(l):int(n) for l,n in v.items() if n} for k,v in annotated.to_dict("index").items()})
    from question_templates import audit, recover
    grammar, patterns = audit(train, labels, groups)
    grammar["test_matched"] = sum(recover(r, patterns) is not None for _,r in test.iterrows())
    report["template_recovery"] = grammar
    destination.write_text(json.dumps(report,indent=2,ensure_ascii=False))


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--data",type=Path)
    args.add_argument("--oof",type=Path)
    args.add_argument("--output",type=Path,default=Path("generator-eda.json"))
    a=args.parse_args()
    inputs=Path("/kaggle/input")
    profile(a.data or next(inputs.rglob("qwen-nf4")).parent/"data",
            a.oof or next(inputs.rglob("corpus-link-nested-oof.csv")), a.output)

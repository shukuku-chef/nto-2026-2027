"""Re-rank citations for a fixed answer using evidence agreements across readers."""

import csv
from collections import Counter
from datetime import date
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from isolated_reader_vote import FILES, FORMATS, INPUT, distance, pairwise_ci, read


OUT = INPUT.parent / "working" / "isolated-citation-support"
WORDS = re.compile(r"[а-яa-z0-9]{3,}", re.I)
NUMBERS = re.compile(r"(?<!\w)\d+(?:[,.]\d+)?")
STOP = set("какой сколько когда почему как что котора который на дату по состоянию города нижнего".split())
MONTHS = "январ феврал март апрел мая июн июл август сентябр октябр ноябр декабр".split()


def terms(text):
    return {word[:5] for word in WORDS.findall(text.lower().replace("ё", "е"))} - STOP


def answer_terms(question, answer, score):
    normalized, valid = score.norm(answer, question.answer_format)
    if not valid or normalized in {"skip", "no_info"}:
        return "", None
    if question.answer_format == "choice":
        choices = json.loads(question.options)
        return re.sub(r"^[abcd][.)]\s*", "", choices["abcd".index(normalized)]), None
    if question.answer_format == "date":
        try:
            d = date.fromisoformat(normalized)
        except ValueError:
            return "", None
        return f"{d.day} {MONTHS[d.month - 1]}", d
    if question.answer_format == "number":
        return "", normalized
    return "", None


def view(row, base, readers, corpus, score):
    original = [int(x) for x in base["evidence"].split()]
    current, valid = score.norm(base["answer"], row.answer_format)
    all_refs, agreeing, groups = Counter(), Counter(), {}
    for (_, family), (answer, proof) in zip(FILES, readers):
        mapped, okay = score.norm(answer, row.answer_format)
        matching = valid and okay and distance(current, mapped) <= .01
        for rank, pid in enumerate(proof):
            all_refs[pid] += 1 / (2 + rank)
            if matching:
                agreeing[pid] += 1 / (2 + rank)
                groups.setdefault(pid, set()).add(family)
    pool = list(dict.fromkeys([*original, *all_refs]))
    question_words = terms(row.question)
    reference, literal = answer_terms(row, base["answer"], score)
    answer_words = terms(reference)
    asked = date.fromisoformat(row.asked_at)
    result = []
    for pid in pool:
        published, body = corpus[pid]
        if published > asked:
            continue
        words = terms(body)
        sentences = re.split(r"(?<=[.!?…])\s+|\n+", body[:1800])
        sentence_words = [terms(t) for t in sentences]
        relevance = [len(question_words & s) / max(1, len(question_words)) for s in sentence_words]
        linear_age = (asked - published).days
        rr = 1 / (1 + original.index(pid)) if pid in original else 0
        basics = [len(question_words & words) / max(1, len(question_words)), max(relevance, default=0),
                  all_refs[pid], rr, math.log1p(linear_age), linear_age <= 7,
                  *(row.answer_format == f for f in FORMATS)]
        if isinstance(literal, float):
            hit = any(score.correct(float(match[0].replace(",", ".")), literal, "number")
                      for match in NUMBERS.finditer(body[:1800]))
        elif isinstance(literal, date):
            hit = published == literal or reference in body.lower()
        else:
            hit = False
        answer_overlap = len(answer_words & words) / max(1, len(answer_words))
        clause_overlap = max((len(answer_words & s) / len(answer_words) * r
                              for s, r in zip(sentence_words, relevance)), default=0) if answer_words else 0.
        conditioned = [agreeing[pid], len(groups.get(pid, ())), agreeing[pid] / max(.01, all_refs[pid]),
                       answer_overlap, clause_overlap, hit]
        result.append((pid, basics, conditioned))
    return result


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    sys.path.insert(0, str(data))
    import score
    import submission

    with zipfile.ZipFile(next(INPUT.rglob("isolated-readers.zip"))) as bundle:
        fit_bytes, held_bytes = [bundle.read("reference/2b/data/" + p) for p in ("train.csv", "test.csv")]
        train, held = read(io.BytesIO(fit_bytes)), read(io.BytesIO(held_bytes))
        models = {part: [read(io.BytesIO(bundle.read(name.removesuffix(".csv") + part + ".csv")))
                         for name, _ in FILES] for part in ("-oof", "")}
    groups = read(data / "train_groups.csv")["group"]
    assert len(train) == 600 and len(held) == 200 and "answer" not in held.columns
    assert set(groups.loc[train.index]).isdisjoint(groups.loc[held.index])
    assert all(set(table.index) == set(frame.index)
               for frame, part in ((train, "-oof"), (held, "")) for table in models[part])
    (OUT / "held-questions.csv").write_bytes(held_bytes)
    with TemporaryDirectory() as temp:
        staged = Path(temp) / "train.csv"
        staged.write_bytes(fit_bytes)
        labels = {item["id"]: item for item in score.load_gold([str(staged)])}
    corpus = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"])
    corpus = {int(p): (date.fromisoformat(str(d)), t) for p, d, t in corpus.itertuples(index=False, name=None)}
    shadow = read(next(INPUT.rglob("shadow-trained.csv"))).loc[held.index]
    reference = next(i for i, (name, _) in enumerate(FILES) if name.endswith("/grounded-support.csv"))
    fit_baseline = models["-oof"][reference]
    proposals = {}
    for rows, base, part in ((train, fit_baseline, "-oof"), (held, shadow, "")):
        for key, row in rows.iterrows():
            if base.at[key, "answer"] in {"skip", "no_info"}:
                continue
            readers = [(model.at[key, "answer"], [int(p) for p in model.at[key, "evidence"].split()])
                       for model in models[part]]
            possible = view(row, base.loc[key], readers, corpus, score)
            if possible:
                proposals[key] = possible

    variants = {}
    for conditioned in (False, True):
        fit, target, weights = [], [], []
        def features(row):
            return row[1] + row[2] if conditioned else row[1]
        for key in train.index.intersection(proposals):
            item = labels[key]
            weight = item["_w"] / len(proposals[key])
            fit.extend(features(row) for row in proposals[key])
            target.extend(row[0] in item["_G"] for row in proposals[key])
            weights.extend([weight] * len(proposals[key]))
        model = HistGradientBoostingClassifier(max_iter=110, learning_rate=.055, max_leaf_nodes=9,
                                               min_samples_leaf=55, l2_regularization=1.5, random_state=42)
        direct, guarded = shadow.copy(), shadow.copy()
        with threadpool_limits(limits=2):
            model.fit(fit, target, sample_weight=np.asarray(weights) / np.mean(weights))
            for key in held.index.intersection(proposals):
                possible = proposals[key]
                probability = model.predict_proba([features(row) for row in possible])[:,1]
                order = np.argsort(-probability, kind="stable")
                refs = [possible[i][0] for i in order]
                direct.at[key, "evidence"] = " ".join(map(str, refs[:5]))
                old = [int(x) for x in shadow.at[key, "evidence"].split()]
                if probability[order[0]] >= .72 and refs[0] not in old:
                    guarded.at[key, "evidence"] = " ".join(map(str, [*old[:4], refs[0]]))
        label = "answer-aware" if conditioned else "question-only"
        variants[f"{label}-direct"], variants[f"{label}-guarded"] = direct, guarded
    gold = {item["id"]: item for item in score.load_gold([str(data / "train.csv")]) if item["id"] in held.index}
    def evaluate(frame):
        return {key: score.score_item(item, dict(answer=frame.at[key,"answer"],
                                               evidence=frame.at[key,"evidence"].split())) for key,item in gold.items()}
    origin = evaluate(shadow)
    metrics = dict(baseline=score.total(list(origin.values())), variants={})
    for name, table in variants.items():
        path = OUT / f"{name}.csv"
        table.to_csv(path, quoting=csv.QUOTE_MINIMAL)
        assert table.answer.equals(shadow.answer)
        assert not submission.validate_rows(submission.read_csv(path, ["qid","answer","evidence"], exact=True),
            submission.read_csv(OUT / "held-questions.csv", ["qid","answer_format"]), set(corpus))
        assert all(corpus[int(pid)][0] <= date.fromisoformat(held.at[key,"asked_at"])
                   for key, row in table.iterrows() for pid in row.evidence.split())
        result = evaluate(table)
        metrics["variants"][name] = dict(S=score.total(list(result.values())),
                                        ci=pairwise_ci(origin, result, groups),
                                        changes=int((table != shadow).any(axis=1).sum()),
                                        sha256=sha256(path.read_bytes()).hexdigest())
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics, flush=True)


if __name__ == "__main__":
    run()

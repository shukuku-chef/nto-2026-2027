"""Compare direct quantity spans to other quantities in the same report."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from nltk.stem.snowball import RussianStemmer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/numeric-contrast-spans")
NUMBER = r"(?<![\d.,])(\d{1,3}(?:[ \xa0]\d{3})+|\d+(?:[,.]\d+)?)"
NOT_LITERAL = re.compile(r"насколько|на сколько|на [^?.]+ больше|по сравнению|между|отношени|вместе|"
                         r"суммарно|в среднем|из них|всего за два|разниц|прибав|сократил")
MEASURES = {
    "руб": r"руб\w*|₽", "человек": r"человек\w*|людей", "%": r"%|процент\w*",
    "км": r"километр\w*|км", "м": r"метр\w*|м", "метров": r"метр\w*|м",
    "минут": r"минут\w*|мин", "мест": r"мест\b|машиномест\w*", "место": r"мест\w*|машиномест\w*",
    "зрителей": r"зрител\w*|болельщик\w*", "квартир": r"квартир\w*", "школ": r"школ\w*",
    "автобусов": r"автобус\w*", "пассажиров": r"пассажир\w*", "участников": r"участник\w*",
    "домов": r"дом\w*|многоквартирн\w+\s+дом\w*",
    "адресов": r"адрес\w*", "площадок": r"площадок|площадк\w*", "детей": r"детей|реб[ея]\w*",
    "тыс. человек": r"(?:тыс\.?|тысяч\w*)\s+(?:человек\w*|людей)",
    "млн человек": r"(?:млн|миллион\w*)\s+(?:человек\w*|турист\w*)",
    "млн руб": r"(?:млн|миллион\w*)\s+(?:руб\w*|₽)",
    "млрд руб": r"(?:млрд|миллиард\w*)\s+(?:руб\w*|₽)",
    "тыс. руб": r"(?:тыс\.?|тысяч\w*)\s+(?:руб\w*|₽)",
    "га": r"гектар\w*|га", "кв. м": r"квадратн\w+\s+метр\w*|кв\.\s*м|м²",
}
UNITS = {key: re.compile(rf"{NUMBER}\s*(?:{value})(?![а-яa-z])") for key, value in MEASURES.items()}
STEM = RussianStemmer().stem
WORDS = re.compile(r"[а-я]{3,}")
STOP = {STEM(word) for word in (
    "сколько какая какой всего это этой наше нашем этот который которая было будет есть стал были "
    "для после перед там чем через если еще около более менее такой прошлый нынешний число ответ"
).split()}
PUNCT = re.compile(r"(?<!тыс\.)(?<!кв\.)(?<=[.!?…])\s+|\n+")


def terms(text):
    return {STEM(x) for x in WORDS.findall(text.lower().replace("ё", "е"))} - STOP


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def norm(value):
    return float(value.replace(" ", "").replace("\xa0", "").replace(",", "."))


def collect(question, rx, docs, ranks):
    wanted = terms(question)
    stats = Counter()
    postings = {}
    for pid, text in docs.items():
        hits = []
        for line in PUNCT.split(text.lower().replace("ё", "е")):
            for hit in rx.finditer(line):
                window = line[max(0, hit.start() - 115):hit.end() + 85]
                matched = wanted & terms(window)
                hits.append((norm(hit[1]), matched, hit.start(), len(line)))
        if hits:
            postings[pid] = hits
        stats.update(wanted & terms(text))
    weights = {word: math.log1p(len(docs) / (1 + stats[word])) for word in sorted(wanted)}
    by_value = defaultdict(list)
    for pid, hits in postings.items():
        for value, matched, pos, size in hits:
            rival = set.union(set(), *(keys for other, keys, _, _ in hits if other != value))
            own = sum(weights[key] for key in sorted(matched))
            excess = sum(weights[key] for key in sorted(matched - rival))
            deficit = sum(weights[key] for key in sorted(rival - matched))
            score = (own, len(matched), -pos, -size, excess, deficit, len(rival))
            by_value[value].append((pid, score))
    scores = {}
    for value, hits in by_value.items():
        unique = {}
        for pid, score in hits:
            if pid not in unique or score > unique[pid]:
                unique[pid] = score
        order = sorted(unique, key=lambda p: (unique[p][:4], sum(ranks[p]), -p), reverse=True)
        if unique[order[0]][1] < 2:
            continue
        top = order[0]
        own, count, pos, size, excess, deficit, rivals = unique[top]
        features = [own / max(1, len(wanted)), count, pos / 150, size / 300,
                    len(order), max(ranks[top]), sum(ranks[top]), *(float(x > 0) for x in ranks[top]),
                    np.mean([unique[p][0] for p in order[:4]]), max(unique[p][1] for p in order), value == 0,
                    np.log1p(abs(value))]
        contrasts = [excess, deficit, rivals, max(unique[p][4] for p in order),
                     np.mean([unique[p][4] for p in order[:4]])]
        scores[value] = (features, contrasts, order[:5])
    return scores


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    story = next(INPUT.rglob("independent-story-ranks.json")).parent
    folds_dir = next(INPUT.rglob("four-ids-0.json")).parent
    sys.path.insert(0, str(data))
    import score
    import submission

    rank_files = [(next(p for p in INPUT.rglob("ranks.json") if p.parent.name == key), field)
                  for key, field in (("local-window-retrieval", "whole"), ("contrastive-retrieval", "adapted"))]
    ranks = [(json.loads(path.read_bytes()), mode) for path, mode in rank_files]
    train, test = [read(data / f"{part}.csv") for part in ("train", "test")]
    questions = pd.concat([train, test])
    groups = read(data / "train_groups.csv")["group"]
    baseline = pd.concat([read(story / f"pool-followup{suffix}.csv") for suffix in ("-oof", "")])
    assert baseline.index.equals(questions.index) and baseline.index.is_unique
    corpus = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"]).set_index("post_id")
    docs = corpus["text"].to_dict()
    days = corpus["date"].astype(str).to_dict()
    gold = {item["id"]: item for item in score.load_gold([str(data / "train.csv")])}
    meta = {}
    for qid, row in questions.iterrows():
        if row.answer_format != "number" or row.unit not in UNITS or NOT_LITERAL.search(row.question.lower()):
            continue
        views = [{p: 1 / (1 + i) for i, p in enumerate(rank[qid][mode][:24]) if days[p] <= row.asked_at}
                 for rank, mode in ranks]
        retrieval = {p: [view.get(p, 0) for view in views] for p in sorted(views[0].keys() | views[1].keys())}
        candidates = collect(row.question, UNITS[row.unit], {p: docs[p] for p in retrieval}, retrieval)
        incumbent = baseline.at[qid, "answer"]
        try:
            old_value = norm(incumbent)
        except ValueError:
            old_value = None
        if not candidates:
            continue
        meta[qid] = [(value, [*base, float(value == old_value)], extra, refs)
                     for value, (base, extra, refs) in sorted(candidates.items())]
    def features(offer, treatment):
        return offer[1] + (offer[2] if treatment else [])

    gold_rows = {qid: score.score_item(item, dict(answer=baseline.at[qid, "answer"],
                                                  evidence=baseline.at[qid, "evidence"].split()))
                 for qid, item in gold.items()}
    folds = []
    seen = set()
    for fold in range(4):
        held = set(json.loads((folds_dir / f"four-ids-{fold}.json").read_bytes()))
        fit = set(train.index) - held
        assert not seen & held and not set(groups.loc[sorted(fit)]).intersection(groups.loc[sorted(held)])
        seen.update(held)
        folds.append((fit, held))
    assert seen == set(train.index)
    folds.append((seen, set(test.index)))
    output = {}
    for treatment in (False, True):
        for gated in (False, True):
            output[treatment, gated] = baseline.copy()
        for fit, held in folds:
            x, y, w = [], [], []
            for qid in sorted(fit & meta.keys()):
                for offer in meta[qid]:
                    value, _, _, refs = offer
                    item = score.score_item(gold[qid], dict(answer=value, evidence=refs))
                    x.append(features(offer, treatment))
                    y.append(int(item["a"] > 0 and item["grounded"]))
                    w.append(gold[qid]["_w"] / len(meta[qid]))
            with threadpool_limits(limits=2):
                model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=500, random_state=42))
                model.fit(x, y, logisticregression__sample_weight=np.array(w) / np.mean(w))
            for qid in sorted(held & meta.keys()):
                offers = meta[qid]
                values = model.predict_proba([features(offer, treatment) for offer in offers])[:, 1]
                winner = int(np.argmax(values))
                value, base, extra, refs = offers[winner]
                incumbent = next((values[i] for i, offer in enumerate(offers) if offer[1][-1]), 0.0)
                if base[-1]:
                    continue
                margin = values[winner] - max(incumbent, max((p for i, p in enumerate(values) if i != winner), default=0.0))
                for gated in (False, True):
                    if not gated or (values[winner] >= .75 and margin >= .20 and base[1] >= 3):
                        output[treatment, gated].loc[qid] = [format(value, ".12g"), " ".join(map(str, refs))]
    metrics = dict(baseline=score.total(list(gold_rows.values())),
                   selected={p: int(q.index.isin(meta).sum()) for p, q in zip(("train", "test"), (train, test))},
                   rank_sha256={k: sha256(p.read_bytes()).hexdigest() for p, k in rank_files}, arms={})
    for (contrasts, gated), result in output.items():
        name = f"{'contrast' if contrasts else 'control'}-{'guarded' if gated else 'direct'}"
        report = {}
        for part, questions_part in zip(("train", "test"), (train, test)):
            file = OUT / f"{name}-{part}.csv"
            rows = result.loc[questions_part.index]
            assert all(days[int(pid)] <= questions_part.at[qid, "asked_at"]
                       for qid, sample in rows.iterrows() for pid in sample.evidence.split())
            rows.to_csv(file)
            assert not submission.validate_rows(submission.read_csv(file, ["qid", "answer", "evidence"], exact=True),
                submission.read_csv(data / f"{part}.csv", ["qid", "answer_format"]), set(days))
            report[part] = dict(changes=int((rows["answer"] != baseline.loc[rows.index, "answer"]).sum()),
                                sha256=sha256(file.read_bytes()).hexdigest())
            if part == "train":
                items = [score.score_item(gold[qid], dict(answer=row.answer, evidence=row.evidence.split()))
                         for qid, row in rows.iterrows()]
                report[part]["S"] = score.total(items)
        metrics["arms"][name] = report
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics, flush=True)


if __name__ == "__main__":
    run()

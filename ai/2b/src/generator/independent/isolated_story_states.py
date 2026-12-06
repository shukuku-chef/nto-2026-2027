"""Use event-state transitions to verify status and yes/no answers."""

from collections import Counter
from datetime import date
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
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from isolated_reader_vote import FILES, INPUT, pairwise_ci, read


OUT = INPUT.parent / "working" / "isolated-story-states"
STATES = ("promised", "postponed", "cancelled", "done")
ANSWERS = {"status": (*STATES, "no_info"), "yesno": ("yes", "no", "no_info")}
PATTERNS = {
    "promised": re.compile(r"планиру|намеч|намечен|обеща|назначен|откроется|состоится|запустят|"
                           r"долж(?:ен|на|но|ны)|ожидает|намерен|объявлен срок"),
    "postponed": re.compile(r"перенес|отлож|отсроч|перенос|сдвинут|продлили срок"),
    "cancelled": re.compile(r"отмен[еия]|не состоится|отказалис[ья]|принято решение не|"
                             r"не будет провод|прекратили подготов"),
    "done": re.compile(r"открыли|открыт[аоы]?\b|начали|началось|запустили|заработал|"
                       r"состоял[аось]|заверш[её]н|завершили|ввели в эксплуатац"),
}
NEGATION = re.compile(r"(?:не|не был[аои]?)\s+$")
WORD = re.compile(r"[а-яa-z0-9]{3,}", re.I)
STOP = set("какой сколь как что уже стал был после когда город нижни сообщ публи".split())


def words(text):
    return {token[:5] for token in WORD.findall(text.lower().replace("ё", "е"))} - STOP


def events(row, ids, corpus):
    goal = words(row.question)
    phases = {}
    for pid in ids:
        day, text = corpus[pid]
        for line in re.split(r"(?<=[.!?…])\s+|\n+", text[:2500]):
            local = words(line)
            overlap = len(goal & local) / max(1, len(goal))
            if overlap < .12:
                continue
            line = line.lower().replace("ё", "е")
            for name, cue in PATTERNS.items():
                match = cue.search(line)
                if match is None or NEGATION.search(line[max(0, match.start() - 13):match.start()]) and name == "done":
                    continue
                phases.setdefault(name, []).append((overlap, day, pid))
    for name in phases:
        phases[name].sort(reverse=True)
    return phases


def options(row, readers, present, corpus, score):
    asked = date.fromisoformat(row.asked_at)
    original = [int(x) for x in present["evidence"].split()]
    ref_votes = Counter(pid for _, citations in readers for pid in citations)
    ids = list(dict.fromkeys([*original, *ref_votes]))
    ids = [pid for pid in ids if corpus[pid][0] <= asked]
    phases = events(row, ids, corpus)
    chrono = [max((s[1] for s in phases.get(name, ()) if s[0] >= .22), default=None) for name in STATES]
    latest = max((x for x in chrono if x is not None), default=None)
    ranking = []
    for candidate in ANSWERS[row.answer_format]:
        supported, families = Counter(), set()
        votes = 0
        for (_, group), (raw, citations) in zip(FILES, readers):
            value, okay = score.norm(raw, row.answer_format)
            if not okay or value != candidate:
                continue
            votes += 1
            families.add(group)
            supported.update(citations)
        shortlist = sorted(ids, key=lambda p: (supported[p], ref_votes[p]), reverse=True)
        evidence = shortlist[:5] if candidate != "no_info" else []
        basic = [votes, len(families), sum(supported.values()), max(supported.values(), default=0),
                 candidate == present["answer"], row.answer_format == "status",
                 *(candidate == x for x in (*STATES, "yes", "no", "no_info"))]
        state_features = []
        for state, day in zip(STATES, chrono):
            signals = phases.get(state, ())
            state_features.extend([len({x[2] for x in signals}), max((x[0] for x in signals), default=0),
                                   max((x[0] for x in signals if x[2] in evidence), default=0),
                                   0 if day is None else 1 / (1 + (asked - day).days), day is not None and day == latest])
        state_features += [bool(pattern.search(row.question.lower())) for pattern in PATTERNS.values()]
        ranking.append((dict(answer=candidate, evidence=evidence), basic, state_features))
    return ranking


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    sys.path.insert(0, str(data))
    import score
    import submission

    with zipfile.ZipFile(next(INPUT.rglob("isolated-readers.zip"))) as bundle:
        train_bytes, held_bytes = [bundle.read("reference/2b/data/" + p) for p in ("train.csv","test.csv")]
        train, held = read(io.BytesIO(train_bytes)), read(io.BytesIO(held_bytes))
        outputs = {suffix: [read(io.BytesIO(bundle.read(name.removesuffix(".csv") + suffix + ".csv")))
                            for name, _ in FILES] for suffix in ("-oof", "")}
    groups = read(data / "train_groups.csv")["group"]
    assert len(train) == 600 and len(held) == 200 and "answer" not in held.columns
    assert set(groups.loc[train.index]).isdisjoint(groups.loc[held.index])
    assert all(set(table.index) == set(frame.index)
               for frame, part in ((train, "-oof"), (held, "")) for table in outputs[part])
    (OUT / "held-questions.csv").write_bytes(held_bytes)
    with TemporaryDirectory() as temp:
        path = Path(temp) / "train.csv"
        path.write_bytes(train_bytes)
        labels = {item["id"]: item for item in score.load_gold([str(path)])}
    corpus = pd.read_parquet(data / "corpus.parquet", columns=["post_id","date","text"])
    corpus = {int(p): (date.fromisoformat(str(d)), t) for p, d, t in corpus.itertuples(index=False,name=None)}
    shadow = read(next(INPUT.rglob("shadow-trained.csv"))).loc[held.index]
    train_base = outputs["-oof"][next(i for i, (name, _) in enumerate(FILES) if name.endswith("/grounded-support.csv"))]

    banks = {}
    for rows, base, part in ((train, train_base, "-oof"), (held, shadow, "")):
        for row in rows.itertuples():
            if row.answer_format not in ANSWERS:
                continue
            k = row.Index
            readers = [(model.at[k,"answer"], [int(p) for p in model.at[k,"evidence"].split()])
                       for model in outputs[part]]
            banks[k] = options(row, readers, base.loc[k], corpus, score)
    predictions = {}
    for temporal in (False, True):
        x, y, w = [], [], []
        def features(x):
            return x[1] + x[2] if temporal else x[1]
        for key in train.index.intersection(banks):
            item = labels[key]
            options_for_key = banks[key]
            x.extend(features(candidate) for candidate in options_for_key)
            y.extend(score.score_item(item, candidate[0])["s"] for candidate in options_for_key)
            w.extend([item["_w"] / len(options_for_key)] * len(options_for_key))
        model = HistGradientBoostingRegressor(max_iter=100, learning_rate=.055, max_leaf_nodes=9,
                                              min_samples_leaf=40, l2_regularization=1.2, random_state=42)
        direct, guarded = shadow.copy(), shadow.copy()
        with threadpool_limits(limits=2):
            model.fit(x, y, sample_weight=np.asarray(w) / np.mean(w))
            for key in held.index.intersection(banks):
                choices = banks[key]
                rank = model.predict([features(offer) for offer in choices])
                selected = int(rank.argmax())
                offer = choices[selected][0]
                prediction = (offer["answer"], " ".join(map(str, offer["evidence"])))
                direct.loc[key] = prediction
                old = [i for i, (p, _, _) in enumerate(choices) if p["answer"] == shadow.at[key,"answer"]]
                if rank[selected] >= .70 and old and rank[selected] - rank[old[0]] >= .35:
                    guarded.loc[key] = prediction
        name = "states" if temporal else "votes"
        predictions[f"{name}-direct"], predictions[f"{name}-guarded"] = direct, guarded
    gold = {item["id"]: item for item in score.load_gold([str(data / "train.csv")]) if item["id"] in held.index}
    def evaluate(table):
        return {key:score.score_item(item,dict(answer=table.at[key,"answer"],evidence=table.at[key,"evidence"].split()))
                for key,item in gold.items()}
    origin = evaluate(shadow)
    metrics = dict(baseline=score.total(list(origin.values())), variants={})
    for name, table in predictions.items():
        path = OUT / f"{name}.csv"
        table.to_csv(path)
        assert not submission.validate_rows(submission.read_csv(path, ["qid","answer","evidence"], exact=True),
            submission.read_csv(OUT / "held-questions.csv", ["qid","answer_format"]), set(corpus))
        assert all(corpus[int(p)][0] <= date.fromisoformat(held.at[k,"asked_at"])
                   for k, row in table.iterrows() for p in row.evidence.split())
        after = evaluate(table)
        metrics["variants"][name] = dict(S=score.total(list(after.values())),
                                        CI=pairwise_ci(origin,after,groups),
                                        changes=int((table != shadow).any(axis=1).sum()))
    (OUT / "metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(metrics, flush=True)


if __name__ == "__main__":
    run()

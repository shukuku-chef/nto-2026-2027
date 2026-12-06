"""Compare calendar pairs with and without shared entity features."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from threadpoolctl import threadpool_limits

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/calendar-pair-identity")
TOKEN = re.compile(r"[а-яa-z]{4,}")
QUOTED = re.compile(r"[«„\"]([^»”“\"\n]{3,48})[»”“\"]")
NUMBERED = re.compile(r"(?:маршрут|трамва|школ|поликлиник|больниц)\w*\s*(?:№|номер)\s*(\d{1,4})")
REPORT = re.compile(r"^(?:перв\w*\s+|последн\w*\s+)?(?:новост|сообщени|объявлени|публикаци)\w*")
PLAN = re.compile(r"планир|объявленн|планов|перенес|должн|по графику|срок")
ACTUAL = re.compile(r"открыли|открылс|запустил|вышл|начал|заработал|состоял|прошел|закрыли")
DROP = set("скольк после через перво первы первы начал конец когда между того этом котор каког како после ранее срок новос день дней время месяц сообщ лет нии".split())


def normalize(text):
    return text.lower().replace("ё", "е")


def words(text):
    return {word[:5] for word in TOKEN.findall(normalize(text))} - DROP


def ids(text):
    names = {normalize(m[1]).strip() for m in QUOTED.finditer(text)
             if len(m[1].split()) <= 5 and not re.search(r"ссылка|подписаться|%|имя", normalize(m[1]))}
    return names | {f"номер {m[1]}" for m in NUMBERED.finditer(normalize(text))}


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def split_question(text):
    text = normalize(text).split("?", 1)[0].strip()
    matched = re.search(r"(?:\bот\s+|\bс момента\s+|\bс начала\s+)(.+?)\s+до\s+(.+)$", text)
    if not matched:
        matched = re.search(r"\bмежду\s+(.+?)\s+и\s+(?=(?:перв\w*\s+|втор\w*\s+)?(?:новост|сообщен|объявлен|публикац|открыт|запуск|дат|решен))(.+)$", text)
    if matched:
        scopes = matched.groups()
        if all(len(words(scope)) >= 2 for scope in scopes):
            return scopes
    return None


def fraction(scope, context):
    return len(scope & context) / max(1, len(scope))


def source_candidates(scope, other, all_terms, candidates):
    report = bool(REPORT.search(scope))
    planned = bool(PLAN.search(scope))
    terms, rival = words(scope), words(other)
    out = []
    for pid, final_rank, pub, entries, concepts, text_terms in candidates:
        for day, kind, fragment in entries:
            if report and kind != 0:
                continue
            if day > pub and kind != 0 and not planned:
                continue
            near = words(fragment)
            a, b = fraction(terms, near), fraction(rival, near)
            global_match = fraction(terms, text_terms)
            if len(near & terms) < 1:
                continue
            reliability = .52 * a + .2 * global_match + .15 * fraction(all_terms, near) - .08 * b + .12 * final_rank
            local = [a, b, a - b, global_match, reliability, final_rank,
                     kind == 0, kind == 3, kind in (1, 2), report, planned,
                     bool(ACTUAL.search(fragment)), bool(PLAN.search(fragment)),
                     math.log1p(abs((day - pub).days))]
            out.append((day, pid, concepts, near, local))
    return sorted(out, key=lambda x: (-x[-1][4], x[0], x[1]))[:20]


def pair_candidates(scopes, docset, question, unit, asked, priors):
    terms = words(question)
    name_frequency = Counter(name for _, _, _, _, concepts, _ in docset for name in concepts)
    lists = [source_candidates(side, other, terms, docset) for side, other in (scopes, scopes[::-1])]
    scores = []
    for a, l, li, la, lx in lists[0]:
        for b, r, ri, lb, rx in lists[1]:
            if l == r or a >= b or (b > asked and not PLAN.search(scopes[1])):
                continue
            months = (b.year - a.year) * 12 + b.month - a.month - (b.day < a.day)
            value = (b - a).days if unit == "дней" else months
            refs = [l, r]
            scopes_strength = min(lx[0], rx[0])
            common = li & ri
            base = [scopes_strength] + lx + rx + [math.log1p(value),
                              len(set(refs) & priors), unit == "дней", fraction(terms, la | lb),
                              lx[4] + rx[4], min(lx[4], rx[4])]
            shared = [len(common), sum(1 / math.log2(2 + name_frequency[x]) for x in sorted(common)),
                      float(any(x.startswith("номер ") for x in common)),
                      len((la & lb) - terms), bool(li and ri and not common)]
            scores.append((value, refs, base, shared))
    return scores


def evaluate():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    story = next(INPUT.rglob("independent-story-ranks.json")).parent
    fold_dir = next(INPUT.rglob("four-ids-0.json")).parent
    sys.path[:0] = [str(data), str(next(INPUT.rglob("quantities.py")).parent)]
    import quantities
    import score
    import submission

    train, test = [read(data / f"{part}.csv") for part in ("train", "test")]
    q = pd.concat([train, test])
    groups = read(data / "train_groups.csv")["group"]
    gold = {item["id"]: item for item in score.load_gold([str(data / "train.csv")])}
    base = pd.concat([read(story / f"pool-followup{suffix}.csv") for suffix in ("-oof", "")])
    assert base.index.equals(q.index)
    rank_file = next(p for p in INPUT.rglob("ranks.json") if p.parent.name == "identifier-second-hop")
    rank = json.loads(rank_file.read_bytes())
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"]).set_index("post_id")
    days = pd.to_datetime(posts.date).dt.date.to_dict()
    articles = posts.text.to_dict()

    @lru_cache(maxsize=9000)
    def mentions(pid):
        txt, pub = normalize(articles[pid]), days[pid]
        texts = [s for s in re.split(r"(?<=[.!?…])\s+|\n+", txt) if len(s.strip()) >= 8][:16]
        head = " ".join(texts[:3])[:450]
        seen = [(pub, 0, head)]
        for day, offset, kind in quantities.dates(txt[:1600], pub):
            if kind in (1, 2, 3) and abs((day - pub).days) < 420:
                seen.append((day, kind, txt[max(offset - 95, 0):offset + 130]))
        return seen, ids(articles[pid][:1200]), words(head)

    answers = {}
    for qid, row in q.iterrows():
        if row.answer_format != "number" or row.unit not in ("дней", "полных месяцев"):
            continue
        clauses = split_question(row.question)
        if clauses is None:
            continue
        old = [int(pid) for pid in base.at[qid, "evidence"].split()]
        ordered = list(dict.fromkeys([*rank[qid]["control"][:16], *rank[qid]["expanded"], *old]))
        asked = pd.Timestamp(row.asked_at).date()
        packet = [(pid, 1 / (1 + i), days[pid], *mentions(pid))
                  for i, pid in enumerate(ordered[:32]) if days[pid] <= asked]
        candidates = pair_candidates(clauses, packet, row.question, row.unit, asked, set(old))
        if candidates:
            answers[qid] = candidates

    before = {qid: score.score_item(item, dict(answer=base.at[qid, "answer"], evidence=base.at[qid, "evidence"].split()))
              for qid, item in gold.items()}
    spectra = {}
    for qid in gold.keys() & answers.keys():
        spectra[qid] = np.array([score.score_item(gold[qid], dict(answer=value, evidence=refs))["s"] - before[qid]["s"]
                                 for value, refs, _, _ in answers[qid]])
    folds, seen = [], set()
    fitting = set(train.index)
    for fold in range(4):
        held = set(json.loads((fold_dir / f"four-ids-{fold}.json").read_bytes()))
        fit = fitting - held
        assert seen.isdisjoint(held) and set(groups.loc[sorted(fit)]).isdisjoint(groups.loc[sorted(held)])
        seen.update(held)
        folds.append((fit, held))
    assert seen == fitting
    folds.append((fitting, set(test.index)))
    output = {}
    for with_identity in (False, True):
        def features(qid):
            return [x + (extra if with_identity else []) for _, _, x, extra in answers[qid]]
        direct, guarded = base.copy(), base.copy()
        for fit, hold in folds:
            fit_ids = sorted(fit & answers.keys())
            X = np.vstack([features(qid) for qid in fit_ids])
            y = np.concatenate([spectra[qid] for qid in fit_ids])
            weight = np.repeat([gold[qid]["_w"] / len(spectra[qid]) for qid in fit_ids],
                               [len(spectra[qid]) for qid in fit_ids])
            with threadpool_limits(limits=2):
                model = GradientBoostingRegressor(n_estimators=90, learning_rate=.055, max_depth=2,
                                                  min_samples_leaf=15, random_state=42, loss="huber")
                model.fit(X, y, sample_weight=weight / np.mean(weight))
            for qid in sorted(hold & answers.keys()):
                utility = model.predict(features(qid))
                chosen = int(np.argmax(utility))
                value, refs, metadata, unused = answers[qid][chosen]
                result = [str(value), " ".join(map(str, refs))]
                direct.loc[qid] = result
                if utility[chosen] >= .30 and metadata[0] >= .32:
                    guarded.loc[qid] = result
        name = "identity" if with_identity else "control"
        output[f"{name}-direct"] = direct
        output[f"{name}-guarded"] = guarded
    metrics = dict(baseline=score.total(list(before.values())),
                   selected={p: int(q.index.isin(answers).sum()) for p, q in zip(("train", "test"), (train, test))},
                   rank_sha256=sha256(rank_file.read_bytes()).hexdigest(), arms={})
    for mode, result in output.items():
        metrics["arms"][mode] = {}
        for part, frame in zip(("train", "test"), (train, test)):
            path = OUT / f"{mode}-{part}.csv"
            sample = result.loc[frame.index]
            sample.to_csv(path)
            assert not submission.validate_rows(submission.read_csv(path, ["qid", "answer", "evidence"], exact=True),
                submission.read_csv(data / f"{part}.csv", ["qid", "answer_format"]), set(days))
            assert all(days[int(pid)] <= pd.Timestamp(frame.at[qid, "asked_at"]).date()
                       for qid, row in sample.iterrows() for pid in row.evidence.split())
            row = dict(changes=int((sample != base.loc[frame.index]).any(axis=1).sum()),
                       sha256=sha256(path.read_bytes()).hexdigest())
            if part == "train":
                row["S"] = score.total([score.score_item(gold[qid], dict(answer=r.answer, evidence=r.evidence.split()))
                                        for qid, r in sample.iterrows()])
            metrics["arms"][mode][part] = row
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics, flush=True)


if __name__ == "__main__":
    evaluate()

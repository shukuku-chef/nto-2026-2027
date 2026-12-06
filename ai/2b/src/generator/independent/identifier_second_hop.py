"""Extend retrieval with quoted names and typed numbers repeated across sources."""

from collections import Counter, defaultdict
from functools import lru_cache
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
OUT = Path("/kaggle/working/identifier-second-hop")
NAME = re.compile(r"[«„\"]([А-ЯЁ0-9][^»”“\"\n]{2,45})[»”“\"]")
IDENTIFIER = re.compile(r"\b(трамва\w*|маршрут\w*|школ\w*|поликлиник\w*|больниц\w*)\s*(?:№|номер)\s*(\d{1,4})", re.I)
WORDS = re.compile(r"[а-яa-z]{3,}")
STEM = RussianStemmer().stem
IGNORE = {"ссылка", "имя", "подписаться", "ник", "фото", "видео", "мы в max", "мы в мах"}
ANSWER_LITERAL = re.compile(r"\d+(?:[,.]\d+)?")


@lru_cache(maxsize=60_000)
def term(word):
    return STEM(word)


def normalize(text):
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def tokens(text):
    return frozenset(term(word) for word in WORDS.findall(normalize(text)))


def keys(text):
    found = {f"name:{normalize(hit[1])}" for hit in NAME.finditer(text)
             if normalize(hit[1]) not in IGNORE and len(hit[1].split()) <= 5}
    for hit in IDENTIFIER.finditer(text):
        prefix = hit[1].lower()[:4]
        found.add(f"id:{prefix}:{hit[2]}")
    return found


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def add_sources(postings, question, topic, seed_ids, seen_keys, corpus, when, terms, max_new):
    direct = keys(question)
    votes = Counter()
    for pid in seed_ids:
        if len(terms(pid) & topic) >= 2:
            votes.update(seen_keys[pid])
    strongest = sorted((key for key, n in votes.items() if n >= 2 or key in direct),
                       key=lambda k: (-int(k in direct), -votes[k], len(postings[k]), k))[:5]
    allowed = [key for key in strongest if 3 <= len(postings[key]) <= 360]
    scores = defaultdict(float)
    for key in allowed:
        for pid in postings[key]:
            if corpus[pid][0] <= when:
                scores[pid] += (1 + math.log(votes[key])) * (1.3 if key.startswith("id:") else 1) / math.log2(2 + len(postings[key]))
    exclude = set(seed_ids)
    items = [(pid, score, len(terms(pid) & topic)) for pid, score in scores.items()
             if pid not in exclude and len(terms(pid) & topic) >= 2]
    items.sort(key=lambda t: (-(t[1] + .1 * min(t[2], 8)), -t[2], t[0]))
    return [pid for pid, _, _ in items[:max_new]], scores


def evaluate():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    story = next(INPUT.rglob("independent-story-ranks.json")).parent
    fold_folder = next(INPUT.rglob("four-ids-0.json")).parent
    sys.path.insert(0, str(data))
    import score
    import submission

    rank_file = next(p for p in INPUT.rglob("ranks.json") if p.parent.name == "local-window-retrieval")
    raw = rank_file.read_bytes()
    ranks = json.loads(raw)
    assert sha256(raw).hexdigest() == json.loads(rank_file.with_name("metrics.json").read_bytes())["ranks_sha256"]
    train, test = [read(data / f"{part}.csv") for part in ("train", "test")]
    questions = pd.concat([train, test])
    baseline = pd.concat([read(story / f"pool-followup{suffix}.csv") for suffix in ("-oof", "")])
    assert questions.index.equals(baseline.index) and questions.index.is_unique
    groups = read(data / "train_groups.csv")["group"]
    gold = {item["id"]: item for item in score.load_gold([str(data / "train.csv")])}
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"])
    corpus = {int(r.post_id): (str(r.date), r.text) for r in posts.itertuples(index=False)}
    postings = defaultdict(list)
    key_map = {}
    for pid, (_, text) in corpus.items():
        key_map[pid] = keys(text[:1550])
        for key in key_map[pid]:
            postings[key].append(pid)

    @lru_cache(maxsize=18_000)
    def doc_terms(pid):
        return tokens(corpus[pid][1][:1100])

    reports = {}
    matrices = {}
    for qid, row in questions.iterrows():
        old = [int(pid) for pid in baseline.at[qid, "evidence"].split()]
        initial = [pid for pid in ranks[qid]["whole"] if corpus[pid][0] <= row.asked_at][:24]
        window = {pid: 1 / (1 + i) for i, pid in enumerate(ranks[qid]["window"][:24])
                  if corpus[pid][0] <= row.asked_at}
        assert len(set(initial)) == 24
        head = list(dict.fromkeys([*old, *initial[:8], *list(window)[:4]]))
        question_terms = tokens(row.question)
        addition, anchors = add_sources(postings, row.question, question_terms, head, key_map, corpus,
                                        row.asked_at, doc_terms, 20)
        new = [pid for pid in addition if pid not in initial[:16]]
        expanded = list(dict.fromkeys([*initial[:16], *new, *initial[16:]]))[:24]
        reports[qid] = {"control": initial, "expanded": expanded, "old": old}
        whole = {pid: 1 / (1 + i) for i, pid in enumerate(initial)}
        answer = baseline.at[qid, "answer"].replace(",", ".")
        for mode, ids in reports[qid].items():
            if mode == "old":
                continue
            pool = list(dict.fromkeys([*old, *ids]))
            rows = []
            for pid in pool:
                published, article = corpus[pid]
                matching = len(doc_terms(pid) & question_terms)
                freq = sum(1 / math.log2(2 + len(postings[key])) for key in sorted(key_map[pid]))
                literal = answer in ANSWER_LITERAL.findall(article[:1400].replace(",", ".")) if ANSWER_LITERAL.fullmatch(answer) else False
                rows.append([matching, matching / max(1, len(question_terms)), anchors[pid], freq,
                             whole.get(pid, 0), window.get(pid, 0), (1 / (1 + old.index(pid))) if pid in old else 0,
                             literal, bool(set(key_map[pid]) & keys(row.question)),
                             math.log1p(max(0, int((pd.Timestamp(row.asked_at) - pd.Timestamp(published)).days))),
                             *(row.answer_format == fmt for fmt in ("choice", "yesno", "number", "status", "date"))])
            matrices[qid, mode] = (pool, rows)

    all_train = set(train.index)
    folds = []
    seen = set()
    for fold in range(4):
        held = set(json.loads((fold_folder / f"four-ids-{fold}.json").read_bytes()))
        fit = all_train - held
        assert seen.isdisjoint(held) and set(groups.loc[sorted(fit)]).isdisjoint(groups.loc[sorted(held)])
        seen.update(held)
        folds.append((fit, held))
    assert seen == all_train
    folds.append((all_train, set(test.index)))
    output = {"control": baseline.copy(), "expanded": baseline.copy()}
    for mode in output:
        for fit, held in folds:
            x, y, w = [], [], []
            for qid in sorted(fit):
                pids, features = matrices[qid, mode]
                relevant = set(gold[qid]["_G"])
                x.extend(features)
                y.extend(pid in relevant for pid in pids)
                w.extend([gold[qid]["_w"] / len(pids)] * len(pids))
            with threadpool_limits(limits=2):
                fitter = make_pipeline(StandardScaler(), LogisticRegression(C=.25, max_iter=500, random_state=42))
                fitter.fit(x, y, logisticregression__sample_weight=np.array(w) / np.mean(w))
            for qid in sorted(held):
                if baseline.at[qid, "answer"] in ("skip", "no_info"):
                    continue
                pids, features = matrices[qid, mode]
                old = reports[qid]["old"]
                prob = dict(zip(pids, fitter.predict_proba(features)[:, 1]))
                chosen = list(old)
                for pid in sorted(set(pids) - set(old), key=lambda p: (-prob[p], p)):
                    if prob[pid] >= .65 and (len(chosen) < 5 or prob[pid] >= prob[chosen[-1]] + .15):
                        chosen = [*chosen[:4], pid]
                        break
                output[mode].at[qid, "evidence"] = " ".join(map(str, chosen))
    metrics = dict(search={}, arms={})
    for mode, predictions in output.items():
        rows = []
        lost = gained = both = 0
        for qid in train.index:
            label = gold[qid]
            true = set(label["_G"])
            old_candidates = set(reports[qid]["control"])
            mode_candidates = set(reports[qid][mode])
            lost += bool(old_candidates & true and not mode_candidates & true)
            gained += bool(mode_candidates & true and not old_candidates & true)
            both += bool(mode_candidates & true)
            legal = list(true.intersection(mode_candidates | set(reports[qid]["old"])))
            rows.append(score.score_item(label, dict(answer=baseline.at[qid, "answer"], evidence=legal)))
        metrics["search"][mode] = dict(lost=lost, gained=gained, hit=both, ideal_with_archive=score.total(rows))
        outcome = {}
        for part, frame in zip(("train", "test"), (train, test)):
            path = OUT / f"{mode}-{part}.csv"
            pred = predictions.loc[frame.index]
            assert pred["answer"].equals(baseline.loc[frame.index, "answer"])
            assert all(corpus[int(pid)][0] <= frame.at[qid, "asked_at"]
                       for qid, row in pred.iterrows() for pid in row.evidence.split())
            pred.to_csv(path)
            assert not submission.validate_rows(submission.read_csv(path, ["qid", "answer", "evidence"], exact=True),
                submission.read_csv(data / f"{part}.csv", ["qid", "answer_format"]), set(corpus))
            outcome[part] = dict(changes=int((pred["evidence"] != baseline.loc[frame.index, "evidence"]).sum()),
                                 sha256=sha256(path.read_bytes()).hexdigest())
            if part == "train":
                outcome[part]["S"] = score.total([score.score_item(gold[qid], dict(answer=row.answer, evidence=row.evidence.split()))
                                                  for qid, row in pred.iterrows()])
        metrics["arms"][mode] = outcome
    metrics["rank_sha256"] = sha256(raw).hexdigest()
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (OUT / "ranks.json").write_text(json.dumps(reports, sort_keys=True))
    print(metrics, flush=True)


if __name__ == "__main__":
    evaluate()

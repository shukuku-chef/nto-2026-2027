"""Find new evidence by recurring rare terms in dated publications."""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


def words(s):
    return re.findall(r"[а-яa-z0-9]{3,}", s.lower().replace("ё", "е"))


def stems(s):
    return [word[:6] for word in words(s)]


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid")


def load(path):
    return json.loads(path.read_text())


def best(indices, scores, count):
    if len(indices) > count:
        keep = np.argpartition(-scores, count - 1)[:count]
        indices, scores = indices[keep], scores[keep]
    return indices[np.lexsort((indices, -scores))]


def run(data, bank, out):
    sys.path.insert(0, str(data))
    import score

    questions = pd.concat([read(data / f"{part}.csv") for part in ("train", "test")])
    docs = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"])
    doc_ids = docs.post_id.to_numpy()
    stamps = docs.date.astype(str).to_numpy()
    by_id = dict(zip(doc_ids, range(len(doc_ids))))
    word_index = TfidfVectorizer(analyzer=stems, dtype=np.float32, min_df=2,
                                 max_features=150000, binary=True, sublinear_tf=False)
    doc_vectors = word_index.fit_transform(docs.text)
    postings = doc_vectors.tocsc()
    questions_vectors = word_index.transform(questions.question)
    target_dirs = [load(bank / (name + "-search-lists.json")) for name in ("planned", "passage")]
    links = [load(bank / name) for name in ("link-candidates.json", "event-links-candidates.json")]
    base = read(bank / "corpus-link-nested-oof.csv")
    pool = {}
    all_prior = {}

    for j, (qid, row) in enumerate(questions.iterrows()):
        prior = Counter()
        for source in target_dirs:
            for rank, pid in enumerate(source[qid]["rank"][:24]):
                prior[int(pid)] += 1 / (3 + rank)
        for source in links:
            for rank, pid in enumerate(source.get(qid, [])[:12]):
                prior[int(pid)] += .35 / (3 + rank)
        if qid in base.index:
            for rank, pid in enumerate(base.at[qid, "evidence"].split()):
                prior[int(pid)] += .5 / (3 + rank)
        all_prior[qid] = list(prior)
        assert all(stamps[by_id[pid]] <= row.asked_at for pid in prior)
        qv = questions_vectors[j]
        if qv.nnz == 0:
            pool[qid] = []
            continue

        # Weight exact terms in the question before expanding from related posts.
        direct = np.asarray((qv @ postings.T).toarray()).ravel()
        seen = np.array([by_id[pid] for pid in prior], dtype=int)
        support = np.array([prior[pid] for pid in prior]) + direct[seen]
        anchors = best(seen, support, 10)
        need = qv.indices[np.argsort(-qv.data, kind="stable")[:7]]
        expansion = Counter()
        for ix in anchors:
            source_vector = doc_vectors[ix]
            overlap = len(np.intersect1d(need, source_vector.indices))
            if overlap == 0:
                continue
            select = np.argsort(-source_vector.data, kind="stable")[:35]
            for col in source_vector.indices[select]:
                expansion[col] += 1
        query_columns = set(qv.indices)
        learned = [(col, n) for col, n in expansion.items()
                   if n >= 2 and col not in query_columns
                   and 5 <= postings.indptr[col+1] - postings.indptr[col] <= 3500]
        learned.sort(key=lambda t: -t[1] * word_index.idf_[t[0]])
        augmented = np.zeros(len(docs), dtype=np.float32)
        for col, n in learned[:14]:
            sl = slice(postings.indptr[col], postings.indptr[col+1])
            augmented[postings.indices[sl]] += n**.5 * postings.data[sl]
        augmented /= max(float(augmented.max()), .001)

        mask = stamps <= row.asked_at
        mask[seen] = False
        # The expanded terms need at least one lexical link to the original question.
        related = np.flatnonzero(mask & (direct > .025))
        a = best(related, direct[related], 12)
        b = best(related, .64*direct[related] + .36*augmented[related], 12)
        # Interleave the exact and expanded rankings under one joint budget.
        ranked = [int(doc_ids[ix]) for pair in zip(a, b) for ix in pair]
        pool[qid] = list(dict.fromkeys(ranked))[:20]

    out.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(pool, ensure_ascii=False, sort_keys=True).encode()
    (out / "rare-entity-candidates.json").write_bytes(payload)
    results = defaultdict(lambda: np.zeros(7))
    for label in score.load_gold([str(data / "train.csv")]):
        qid = label["id"]
        gold = set(label["_G"])
        if not gold:
            continue
        old = gold & set(all_prior[qid])
        new = gold & set(pool[qid])
        updated = old | new
        values = [1, bool(old), bool(updated), len(old), len(updated), bool(new), bool(len(updated) > len(old))]
        for name in ("all", label["level"], f"{label['level']}/{label['answer_format']}"):
            results[name] += np.asarray(values) * label["_w"]
    summary = {}
    for key, values in results.items():
        w, old, updated, n_old, n_new, found, added = values.tolist()
        summary[key] = {"hit_before": 100*old/w, "hit_after": 100*updated/w,
                        "mean_sources_before": n_old/w, "mean_sources_after": n_new/w,
                        "new_sources_pct": 100*found/w, "recall_improves_pct": 100*added/w}
    report = {"sha256": hashlib.sha256(payload).hexdigest(), "strata": summary}
    (out / "rare-entity-metrics.json").write_text(json.dumps(report, indent=2))
    print("NTO_RARE_ENTITY", json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("data", "bank", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.bank, args.out)

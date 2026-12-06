"""Fit calendar-aware source ranking with 94 stories excluded from training."""

from functools import lru_cache
from hashlib import file_digest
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
from sklearn.feature_extraction.text import CountVectorizer
from threadpoolctl import threadpool_limits

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/isolated-temporal-retrieval")
BUDGET = 96
WORD = re.compile(r"[а-яa-z0-9]{3,}")
STOP = set("скольк каког когда нашем котор такие этот какие какое такой чтобы между после были была время годов даты этом сроко новос".split())
ANNOUNCEMENT = re.compile(r"впервые|перв\w*\s+(?:новост|сообщен|публикац)")
ASOF = re.compile(r"на\s+сегодня|по\s+состоянию|к\s+этому\s+дню|на\s+тот\s+момент")
START = re.compile(r"открыли|запусти|заработал|стартовал|возобновил|началось")
PLAN = re.compile(r"планир|обеща|намерен|намеч|ожида|предстоит")
MONTHS = "январ феврал март апрел мая июн июл август сентябр октябр ноябр декабр".split()
MONTH = re.compile(r"\b(" + "|".join(MONTHS) + r")\w*(?:\s+(20\d\d))?")


def read(path_or_stream):
    return pd.read_csv(path_or_stream, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def normalize(text):
    return text.lower().replace("ё", "е")


def words(text):
    return frozenset(word[:5] for word in WORD.findall(normalize(text))) - STOP


def overlap(ref, source):
    return len(ref & source) / max(1, len(ref))


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def mount():
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    archive = next(INPUT.rglob("isolated-readers.zip"))
    shadow = next(INPUT.rglob("shadow-trained.csv"))
    vector_path = next(INPUT.rglob("archive-vectors.npy"), None)
    if vector_path is None:
        recipe = next(INPUT.rglob("shadow.zip"))
        with zipfile.ZipFile(recipe) as z, z.open("archive-vectors.npy") as src:
            import shutil
            vector_path = Path("/tmp/isolated-temporal-vectors.npy")
            with vector_path.open("wb") as target:
                shutil.copyfileobj(src, target)
    return data, archive, shadow, vector_path


def lexical_scores(posts, questions):
    vocabulary = CountVectorizer(analyzer=lambda text: list(words(text)), min_df=2, dtype=np.float32)
    docs = vocabulary.fit_transform(posts)
    counts = docs.getnnz(axis=0)
    idf = np.log1p((len(posts) - counts + .5) / (counts + .5))
    lengths = docs.getnnz(axis=1)
    mass = 1.2 * (.30 + .70 * lengths / max(1, lengths.mean()))
    docs.data = (docs.data * 2.2 * idf[docs.indices] /
                 (docs.data + np.repeat(mass, np.diff(docs.indptr)))).astype("f")
    docs = docs.tocsc()
    query = vocabulary.transform(questions)
    return docs, query


def top_n(values, n):
    order = np.argpartition(-values, n - 1)[:n]
    return order[np.lexsort((order, -values[order]))]


def run(hybrid=False):
    folder = OUT.with_name("isolated-broad-evidence") if hybrid else OUT
    folder.mkdir(exist_ok=True, parents=True)
    data, archive, shadow_file, vector_file = mount()
    sys.path.insert(0, str(data))
    import score
    import submission

    all_questions = read(data / "train.csv")
    groups = read(data / "train_groups.csv")["group"]
    with zipfile.ZipFile(archive) as zip_in:
        train_bytes, held_bytes = [zip_in.read(f"reference/2b/data/{part}.csv") for part in ("train", "test")]
    train, held = [read(io.BytesIO(raw)) for raw in (train_bytes, held_bytes)]
    assert len(train) == 600 and len(held) == 200 and "answer" not in held.columns
    assert set(groups.loc[train.index]).isdisjoint(groups.loc[held.index])
    assert set(train.index) | set(held.index) == set(all_questions.index)
    questions = pd.concat([train, held])
    (folder / "held-questions.csv").write_bytes(held_bytes)
    shadow = read(shadow_file).loc[held.index]
    with TemporaryDirectory() as working:
        fit_file = Path(working) / "train.csv"
        fit_file.write_bytes(train_bytes)
        fit_gold = {item["id"]: item for item in score.load_gold([str(fit_file)])}

    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"]).set_index("post_id")
    post_ids = posts.index.to_numpy()
    vector = np.load(vector_file, mmap_mode="r")
    assert len(vector) == len(all_questions) + len(posts)
    post_vector = vector[len(all_questions):]
    stamps = pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
    query_position = all_questions.index.get_indexer(questions.index)
    post_index = {pid: j for j, pid in enumerate(post_ids)}
    bodies = posts.text.to_numpy()
    if hybrid:
        lexical_index, lexical_query = lexical_scores(bodies, questions.question)

    @lru_cache(maxsize=32_000)
    def parse(j):
        body = normalize(bodies[j][:1600])
        paragraphs = [line for line in re.split(r"(?<=[.!?…])\s+|\n+", body) if line.strip()][:12]
        head = " ".join(paragraphs[:2])[:350]
        return words(body), words(head), [words(p) for p in paragraphs], bool(START.search(head)), bool(PLAN.search(head))

    def phase(month, question, asked):
        found = [(MONTHS.index(x[1]) + 1, int(x[2] or asked.year)) for x in MONTH.finditer(question)]
        if not found:
            return 0
        return min(abs(month - (year * 12 + m)) for m, year in found)

    candidates = {}
    with threadpool_limits(limits=3):
        for offset in range(0, len(questions), 20):
            ids = query_position[offset:offset + 20]
            cos = vector[ids] @ post_vector.T
            for idx, (qid, row) in enumerate(questions.iloc[offset:offset + 20].iterrows()):
                requested = pd.Timestamp(row.asked_at).date()
                past = stamps <= np.datetime64(requested)
                distance = (np.datetime64(requested) - stamps).astype(int)
                similarity = cos[idx]
                similarity[~past] = -np.inf
                early = bool(ANNOUNCEMENT.search(normalize(row.question)))
                current = bool(ASOF.search(normalize(row.question)))
                active = .03 * np.minimum(1, np.maximum(0, distance) / 270)
                ranked = top_n(similarity, BUDGET)
                rerank = similarity + (active if early else -active)
                alt = top_n(rerank, BUDGET)
                original_order = {j: k + 1 for k, j in enumerate(ranked)}
                if hybrid:
                    lexical = np.asarray(lexical_index[:, lexical_query[offset + idx].indices].sum(axis=1)).ravel()
                    lexical[~past] = -np.inf
                    lexical_top = top_n(lexical, BUDGET)
                    lexical_max = max(1., lexical[lexical_top[0]])
                    lexical_order = {j: k + 1 for k, j in enumerate(lexical_top)}
                    blend = similarity + .13 * lexical / lexical_max
                    blend_top = top_n(blend, BUDGET)
                    channels = zip(ranked, lexical_top, alt, blend_top)
                    first_positions = list(dict.fromkeys(j for block in channels for j in block))[:BUDGET]
                else:
                    first_positions = list(dict.fromkeys([*ranked, *alt]))
                if qid in fit_gold:
                    first_positions += [post_index[pid] for pid in fit_gold[qid]["_G"]
                                        if past[post_index[pid]] and post_index[pid] not in first_positions]
                text = normalize(row.question)
                qterms = words(text)
                number_terms = set(re.findall(r"\d{2,}", text))
                local, timers = [], []
                for j in first_positions:
                    body, head, fragments, start, plan = parse(j)
                    recency = max(0, int(distance[j]))
                    pub = pd.Timestamp(stamps[j]).date()
                    fragment = max((overlap(qterms, f) for f in fragments), default=0.0)
                    local.append([float(similarity[j]), 1 / original_order.get(j, 2 * BUDGET),
                                  overlap(qterms, body), overlap(qterms, head), fragment,
                                  len(number_terms.intersection(body)),
                                  *(row.answer_format == fmt for fmt in ("number", "date", "choice", "yesno", "status"))])
                    if hybrid:
                        local[-1].extend([float(lexical[j] / lexical_max),
                                          1 / lexical_order.get(j, 2 * BUDGET), float(blend[j])])
                    timers.append([math.log1p(recency), phase(pub.year * 12 + pub.month, text, requested),
                                   early, current, early * math.log1p(recency), current * math.log1p(recency),
                                   start, plan, recency <= 7, early and plan, current and start])
                candidates[qid] = (post_ids[first_positions], local, timers, post_ids[ranked])
    control, augmented = {}, {}
    for mode, output in (("lexical", control), ("temporal", augmented)):
        X, y, w = [], [], []
        time_aware = mode == "temporal"
        for qid, row in train.iterrows():
            pids, lexical, timers, _ = candidates[qid]
            X.extend([a + b if time_aware else a for a, b in zip(lexical, timers)])
            evidence = set(fit_gold[qid]["_G"])
            y.extend(pid in evidence for pid in pids)
            w.extend([fit_gold[qid]["_w"] / len(pids)] * len(pids))
        model = HistGradientBoostingClassifier(max_iter=130, max_leaf_nodes=15, learning_rate=.055,
                                              min_samples_leaf=55, l2_regularization=1.5, random_state=42)
        with threadpool_limits(limits=2):
            model.fit(X, y, sample_weight=np.asarray(w) / np.mean(w))
            for qid in held.index:
                pids, lexical, timers, _ = candidates[qid]
                rows = [a + b if time_aware else a for a, b in zip(lexical, timers)]
                probabilities = model.predict_proba(rows)[:, 1]
                ranking = np.lexsort((pids, -probabilities))
                limit = BUDGET if hybrid else 24
                output[qid] = [(int(pids[j]), float(probabilities[j])) for j in ranking[:limit]]
    frozen = {key: [(int(pid), 0.0) for pid in candidates[key][3]] for key in held.index}
    approaches = {"e5": frozen, "lexical": control, "temporal": augmented}
    proposals = {}
    for mode, ranked in approaches.items():
        direct, guarded = shadow.copy(), shadow.copy()
        for key in held.index:
            answer = shadow.at[key, "answer"]
            original = list(map(int, shadow.at[key, "evidence"].split()))
            if answer not in {"skip", "no_info"}:
                direct.at[key, "evidence"] = " ".join(str(p) for p, _ in ranked[key][:5])
                new = [(p, prob) for p, prob in ranked[key] if p not in original and prob >= .65]
                if new:
                    guarded.at[key, "evidence"] = " ".join(map(str, [*original[:4], new[0][0]]))
        proposals[mode] = direct, guarded

    labels = {item["id"]: item for item in score.load_gold([str(data / "train.csv")]) if item["id"] in held.index}
    metrics = dict(held=len(held), stories=int(groups.loc[held.index].nunique()),
                   data_sha256=sha(archive), vectors_sha256=sha(vector_file), metrics={})
    def assessment(predictions):
        return score.total([score.score_item(labels[key], dict(answer=row.answer, evidence=row.evidence.split()))
                            for key, row in predictions.iterrows()])
    metrics["baseline"] = assessment(shadow)
    for method, (direct, guarded) in proposals.items():
        metrics["metrics"][method] = record = {}
        for k in ((5, 24, 96) if hybrid else (5, 24)):
            sample = [(labels[key]["_w"], bool(set(labels[key]["_G"]) & {pid for pid, _ in ranking[:k]}))
                      for key, ranking in approaches[method].items() if labels[key]["_G"]]
            record[f"recall_{k}"] = sum(w * hit for w, hit in sample) / sum(w for w, _ in sample)
        for variant, predictions in (("direct", direct), ("guarded", guarded)):
            path = folder / f"{method}-{variant}.csv"
            predictions.to_csv(path)
            assert not submission.validate_rows(submission.read_csv(path, ["qid", "answer", "evidence"], exact=True),
                submission.read_csv(folder / "held-questions.csv", ["qid", "answer_format"]), set(post_ids))
            assert all(stamps[post_index[int(pid)]] <= np.datetime64(held.at[key, "asked_at"])
                       for key, row in predictions.iterrows() for pid in row.evidence.split())
            record[variant] = dict(S=assessment(predictions),
                                   changes=int((predictions != shadow).any(axis=1).sum()), sha256=sha(path))
    if hybrid:
        frozen_answers = json.loads(next(INPUT.rglob("pools.json")).read_text())
        assert set(frozen_answers) == set(held.index)
        coverage = {}
        proof_ceiling = {}
        for method, rankings in approaches.items():
            ceilings = []
            for key, ranked_docs in rankings.items():
                item = labels[key]
                available = set(frozen_answers[key]["sources"]) | {pid for pid, _ in ranked_docs}
                support = [pid for pid in item["_G"] if pid in available][:5]
                ceilings.append(score.score_item(item, dict(answer=item["answer"], evidence=support)))
            proof_ceiling[method] = score.total(ceilings)
            coverage[method] = {key: [pid for pid, _ in found] for key, found in rankings.items()}
        metrics["perfect_answers_with_reader_and_retrieval_sources"] = proof_ceiling
        path = folder / "rankings.json"
        path.write_text(json.dumps(coverage, sort_keys=True) + "\n")
        metrics["rankings_sha256"] = sha(path)
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics, flush=True)


if __name__ == "__main__":
    run(hybrid="--hybrid" in sys.argv)

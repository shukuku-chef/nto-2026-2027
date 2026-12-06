"""Compare dated whole-post and local-window lexical retrieval."""

from array import array
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/local-window-retrieval")
WORD = re.compile(r"[а-яa-z0-9]{3,}", re.I)
LINE = re.compile(r"(?<=[.!?])\s+|\n+")
STOP = set("когда какой какая какое какие как чем где кто сколько этот эта это года году был была были будет стать "
           "согласно вопрос ответ когда нужно именно после перед если который которая которые уже можно "
           "городе области жителей опубликовано сообщили".split())


def terms(text):
    return [word[:6] for word in WORD.findall(text.lower().replace("ё", "е")) if word not in STOP]


def load_table(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def windows(text):
    sentences = [terms(line) for line in LINE.split(text)]
    previous = []
    for words in sentences:
        if not words:
            continue
        yield from (words[start:start + 44] for start in range(0, len(words), 32))
        if previous:
            yield previous[-17:] + words[:17]
        previous = words


def build_index(texts, vocabulary):
    post_terms = defaultdict(lambda: array("I"))
    window_terms = defaultdict(lambda: array("I"))
    owners, window_length, post_length = array("I"), array("I"), array("I")
    for doc, text in enumerate(texts):
        words = terms(text)
        post_length.append(len(words))
        for token in set(words) & vocabulary:
            post_terms[token].append(doc)
        for fragment in windows(text):
            entries = set(fragment) & vocabulary
            if not entries:
                continue
            window_id = len(owners)
            for token in entries:
                window_terms[token].append(window_id)
            owners.append(doc)
            window_length.append(len(fragment))
    return ({t: np.asarray(x) for t, x in post_terms.items()},
            {t: np.asarray(x) for t, x in window_terms.items()},
            np.asarray(owners), np.asarray(window_length), np.asarray(post_length))


def best(scores, count):
    eligible = np.flatnonzero(scores > 0)
    if len(eligible) <= count:
        return eligible[np.lexsort((eligible, -scores[eligible]))]
    bound = np.partition(scores[eligible], -count)[-count]
    above = eligible[scores[eligible] > bound]
    tied = eligible[scores[eligible] == bound][:count - len(above)]
    pick = np.concatenate((above, tied))
    return pick[np.lexsort((pick, -scores[pick]))]


def lexical(query, past, index, budget=48):
    by_post, by_window, owners, length, post_length = index
    active_windows = np.searchsorted(owners, past)
    doc_score = np.zeros(past, dtype=np.float32)
    window_score = np.zeros(active_windows, dtype=np.float32)
    matches = np.zeros(active_windows, dtype=np.uint8)
    query = sorted(set(query))
    for token in query:
        posts = by_post.get(token)
        if posts is None:
            continue
        df = np.searchsorted(posts, past)
        if df == 0:
            continue
        weight = np.sqrt(np.log1p((past - df + .5) / (df + .5)))
        doc_score[posts[:df]] += weight
        indices = by_window.get(token)
        if indices is not None:
            selected = indices[:np.searchsorted(indices, active_windows)]
            window_score[selected] += weight
            matches[selected] += 1
    doc_score /= np.sqrt(.7 + .3 * post_length[:past] / 65)
    span_score = np.zeros(past, dtype=np.float32)
    coherent = np.flatnonzero(matches >= min(2, max(1, len(query))))
    weights = window_score[coherent] / np.sqrt(.82 + .18 * length[coherent] / 22)
    np.maximum.at(span_score, owners[coherent], weights)
    whole = best(doc_score, budget)
    local = best(span_score, budget)
    return whole, local


def mix(base, extra, budget=48):
    result = {}
    for i, pid in enumerate(base):
        result.setdefault(pid, None)
        if i < len(extra):
            result.setdefault(extra[i], None)
        if len(result) >= budget:
            break
    return list(result)[:budget]


def summarize(ranks, gold, groups, score):
    modes = ("background", "whole", "window")
    stats = defaultdict(lambda: np.zeros(5))
    pairs = defaultdict(lambda: np.zeros(3))
    for item in gold:
        expected = set(item["_G"])
        if not expected:
            continue
        qid = item["id"]
        weight = item["_w"]
        outcomes = {}
        for name in modes:
            ordered = ranks[qid][name]
            got = expected.intersection(ordered)
            rows = np.array([1., bool(expected.intersection(ordered[:24])), bool(got),
                             len(got) == len(expected), score.ap5(ordered, expected)])
            for group in ("all", item["level"], item["answer_format"], item["level"] + "/" + item["answer_format"]):
                stats[group, name] += weight * rows
            outcomes[name] = rows
        pairs[groups[qid]] += weight * np.array([1., outcomes["window"][2] - outcomes["whole"][2],
                                                outcomes["window"][4] - outcomes["whole"][4]])
    report = defaultdict(dict)
    for (group, mode), v in stats.items():
        report[group][mode] = dict(zip(("hit24", "hit48", "all48", "AP5"), (100 * v[1:] / v[0]).tolist()))
    observed = np.asarray(list(pairs.values()))
    rng = np.random.default_rng(7633)
    draws = observed[rng.integers(len(observed), size=(1200, len(observed)))].sum(1)
    return report, np.quantile(100 * draws[:, 1:] / draws[:, :1], [.025, .975], axis=0).T.tolist()


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    sys.path.insert(0, str(data))
    import score

    q = pd.concat([load_table(data / f"{part}.csv")[["question", "asked_at"]] for part in ("train", "test")])
    groups = load_table(data / "train_groups.csv")["group"].to_dict()
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"])
    posts = posts.sort_values(["date", "post_id"]).reset_index(drop=True)
    ids = posts.post_id.to_numpy()
    days = pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
    known_days = dict(zip(ids, days, strict=True))
    queries = {k: terms(row.question) for k, row in q.iterrows()}
    vocabulary = set().union(*queries.values())
    index = build_index(posts.text, vocabulary)
    print("NTO_LOCAL_WINDOW_INDEX", len(posts), len(index[2]), flush=True)

    archive = next(p for p in INPUT.rglob("ranks.json") if p.parent.name == "trained-background-merge")
    raw = archive.read_bytes()
    digest = sha256(raw).hexdigest()
    assert digest == json.loads(archive.with_name("metrics.json").read_bytes())["sha256"]["ranks"]
    prior = json.loads(raw)
    ranks = {}
    for row in q.itertuples():
        cutoff = np.datetime64(row.asked_at, "D")
        past = np.searchsorted(days, cutoff, side="right")
        row_ranks = prior[row.Index]
        background = list(dict.fromkeys([*row_ranks["background"], *row_ranks["adapted"]]))
        whole, local = lexical(queries[row.Index], past, index)
        values = dict(background=background[:48], whole=mix(background, ids[whole].tolist()),
                      window=mix(background, ids[local].tolist()))
        for name, entry in values.items():
            assert len(entry) == 48 and len(set(entry)) == 48, (row.Index, name, len(entry))
            assert all(known_days[p] <= cutoff for p in entry), (row.Index, name)
        ranks[row.Index] = values
    raw = json.dumps(ranks, sort_keys=True).encode()
    (OUT / "ranks.json").write_bytes(raw)
    gold = score.load_gold([str(data / "train.csv")])
    summary, ci = summarize(ranks, gold, groups, score)
    result = dict(coverage=summary, paired_window_minus_whole=dict(hit48=ci[0], AP5=ci[1]),
                  ranks_sha256=sha256(raw).hexdigest(), baseline_sha256=digest, posts=len(posts),
                  windows=len(index[2]), seed=7633)
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2))
    print("NTO_LOCAL_WINDOW_RESULT", json.dumps(result["coverage"]["all"]), flush=True)


if __name__ == "__main__":
    run()

"""Use the identifying clause of a question to enrich retrieval for its main clause."""

from array import array
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from nltk.stem.snowball import RussianStemmer


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/descriptor-bridge")
WORD = re.compile(r"[а-яa-z0-9]{3,}", re.I)
LINE = re.compile(r"(?<=[.!?])\s+|\n+")
SENTENCE = re.compile(r"(?<=[.!])\s+(?=[А-ЯЁA-Z0-9])")
RELATIVE = re.compile(r",\s*(?:куда|откуда|где|котор\w*|(?:в|на|для)\s+котор\w*)\s+", re.I)
ASK = re.compile(r"\b(?:когда|сколько|како\w*|как\s+долго|где|кому|кого|с\s+кем|чего|чем|кто|ли)\b", re.I)
PLACE = re.compile(r"\s(?:в|на|у|возле|около|под)\s+(?:озер\w*|городк\w*|поселк\w*|"
                   r"парк\w*|микрорайон\w*|город\w*|сел\w*|округ\w*|площад\w*)\b",re.I)
CELEBRATION = re.compile(r"гулян\w*|праздник\w*|фестивал\w*|ярмарк\w*|слет\w*",re.I)
NAME = re.compile(r"(?<![а-яa-z])[А-ЯЁ][а-яё]{3,}\b|«[^«»\n]{3,48}»")
LOCAL_NAME = re.compile(r"\b(?:[Вв]|[Ии]з|[Пп]од|на\s+берегу)\s+([А-ЯЁ][а-яё]{3,})\b")
LOCAL_STOP = {"нижн", "новгород", "росс", "област"}
CURRENT_PERIOD = re.compile(r"\b(?:нынешн|этим|текущ)\w*\s+(?:лет|год|весн|осен|зим)\w*",re.I)
STOP = set("какой какая каких какие когда сколько который которого которую где куда откуда как что этого этот "
           "оно она или сами само именно тоже так перед после были была будет году года летний летняя "
           "должен должна должны можно сюда там наша нашей наших который котором которыми первый впервые "
           "самого срок всего еще уже городе города области район района сегодня вчера сообщил говорится "
           "сейчас данному этим этой этот последнего этом согласно того под над между через".split())
STEM = RussianStemmer().stem


@lru_cache(maxsize=120000)
def lemma(token):
    return STEM(token) if token and "а" <= token[0] <= "я" else token


def terms(text):
    tokens = WORD.findall(text.lower().replace("ё", "е"))
    return {lemma(token) for token in tokens if token not in STOP}


def split(question,geographic=False):
    parts = SENTENCE.split(question.strip())
    if len(parts) > 1 and parts[-1].endswith("?") and ASK.search(parts[-1]):
        return " ".join(parts[:-1]), parts[-1]
    marker = RELATIVE.search(question)
    if marker and ASK.search(question[:marker.start()]):
        return question[marker.end():], question[:marker.start()]
    if geographic:
        marker=PLACE.search(question)
        if marker and ASK.search(question[:marker.start()]):
            return question[marker.start():],question[:marker.start()]
    return None


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def build_index(texts):
    indexed = defaultdict(lambda: array("I"))
    sizes = np.zeros(len(texts), dtype=np.float32)
    for i, text in enumerate(texts):
        words = terms(text)
        sizes[i] = len(words)
        for token in words:
            indexed[token].append(i)
    return {token: np.asarray(ids) for token, ids in indexed.items()}, sizes


def top(score, limit):
    eligible = np.flatnonzero(score > 0)
    if len(eligible) > limit:
        border = np.partition(score[eligible], -limit)[-limit]
        larger = eligible[score[eligible] > border]
        equal = eligible[score[eligible] == border][:limit - len(larger)]
        eligible = np.concatenate((larger, equal))
    return eligible[np.lexsort((eligible, -score[eligible]))]


def retrieve(past, text, anchors, target, indexed, sizes, locality_start=None):
    # IDF and the retrieved evidence are both bounded by the question date.
    @lru_cache(maxsize=None)
    def dated(token):
        ids = indexed.get(token, np.array([], dtype=np.uint32))
        stop = np.searchsorted(ids, past)
        weight = np.log1p((past - stop + .5) / (stop + .5))
        return ids[:stop], weight

    def query_score(words):
        scores = np.zeros(past, dtype=np.float32)
        matches = np.zeros(past, dtype=np.uint16)
        for token in sorted(words):
            ids, weight = dated(token)
            scores[ids] += np.sqrt(weight)
            matches[ids] += 1
        scores /= np.sqrt(.68 + .32 * sizes[:past] / 65)
        return scores, matches

    anchored, overlap = query_score(anchors)
    anchored[overlap < min(2, len(anchors))] = 0
    examples = top(anchored, 16)
    profile, named, local, seen = Counter(), Counter(), Counter(), set()
    for pos in examples:
        passages = [(line, terms(line)) for line in LINE.split(text.iloc[pos]) if line.strip()]
        if not passages:
            continue
        best, words = max(passages, key=lambda x: sum(dated(w)[1] for w in sorted(x[1] & anchors)))
        signature = tuple(sorted(words))
        if not (words & anchors) or signature in seen:
            continue
        seen.add(signature)
        profile.update(words - anchors - target)
        named.update(terms(" ".join(NAME.findall(best))) - anchors - target)
        if locality_start is not None:
            places = set()
            for hit in LOCAL_NAME.finditer(text.iloc[pos]):
                nearby = text.iloc[pos][max(0,hit.start()-130):hit.end()+130]
                if len(terms(nearby)&anchors) >= 2:
                    places.update(terms(hit[1]))
            local.update(places - anchors - target - LOCAL_STOP)
    eligible = []
    for word, votes in profile.items():
        ids, weight = dated(word)
        if len(ids) < 3 or len(ids) > .12 * past or (votes < 2 and not named[word]):
            continue
        if not word.isalpha() or len(word) < 3:
            continue
        support = min(votes, 5) ** .68 * np.sqrt(weight) * (1. + .28 * min(named[word], 3))
        eligible.append((support, word))
    aliases = [word for _, word in sorted(eligible, key=lambda p: (-p[0], p[1]))[:10]]
    base, target_hits = query_score(target)
    expanded, entity_hits = query_score(aliases)
    combined = base.copy()
    supported = (target_hits > 0) & (entity_hits > 0)
    combined[supported] += .72 * expanded[supported]
    mixed = top(combined, 48)
    locality = mixed
    places = [w for w in sorted(local,key=lambda w:(-local[w],-dated(w)[1],w))
              if 3 <= len(dated(w)[0]) <= .06*past][:5]
    if places:
        place_score, place_hits = query_score(places)
        _, event_hits = query_score(terms("гулянье праздник фестиваль ярмарка слет"))
        eligible = (place_hits > 0) & (event_hits > 0)
        eligible[:locality_start] = False
        scores = np.where(eligible, combined + .95*place_score, 0)
        locality = top(scores, 48)
        locality = list(dict.fromkeys([*locality,*mixed]))[:48]
    return top(base, 48), mixed, len(aliases), locality, len(places)


def replace_tail(background, variant):
    return list(dict.fromkeys([*background[:24], *variant, *background]))[:48]


def measure(payload, gold, groups):
    reports = defaultdict(lambda: np.zeros(5))
    grouped = defaultdict(lambda: np.zeros(3))
    for item in gold:
        qid = item["id"]
        row = payload[qid]
        refs = set(item["_G"])
        if not row["eligible"] or not refs:
            continue
        values = {}
        for name in ("background", "target", "bridge", "locality"):
            if name not in row:
                continue
            found = refs.intersection(row[name])
            value = np.array([1., bool(found), found == refs, len(found) / len(refs),
                              bool(found - set(row["background"]))])
            values[name] = value
            for scope in ("all", item["level"], item["answer_format"]):
                reports[scope, name] += item["_w"] * value
        a, b = values["bridge"], values["target"]
        grouped[groups[qid]] += item["_w"] * np.array([1., a[1] - b[1], a[2] - b[2]])
    report = defaultdict(dict)
    for (scope, mode), count in reports.items():
        report[scope][mode] = dict(zip(("hit48", "all48", "fraction48", "novel48"),
                                       (100 * count[1:] / count[0]).tolist()))
    cells = np.asarray(list(grouped.values()))
    rng = np.random.default_rng(3589)
    sample = cells[rng.integers(len(cells), size=(1200, len(cells)))].sum(1)
    ci = np.quantile(100 * sample[:, 1:] / sample[:, :1], [.025, .975], axis=0).T.tolist()
    return report, dict(hit48=ci[0], all48=ci[1])


def run(geographic=False,locality=False):
    output=OUT.with_name("descriptor-geographic") if geographic else OUT
    if locality:
        assert geographic
        output=OUT.with_name("descriptor-locality")
    output.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    sys.path.insert(0, str(data))
    import score

    columns=["question","asked_at","answer_format"] if geographic else ["question","asked_at"]
    train,test=[read(data/f"{part}.csv")[columns] for part in ("train","test")]
    groups = read(data / "train_groups.csv")["group"].to_dict()
    questions = pd.concat([train, test])
    docs = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"])
    docs = docs.sort_values(["date", "post_id"]).reset_index(drop=True)
    ids = docs.post_id.to_numpy()
    dates = pd.to_datetime(docs.date).to_numpy(dtype="datetime64[D]")
    published = dict(zip(ids, dates, strict=True))
    indexed, sizes = build_index(docs.text)
    print("NTO_DESCRIPTOR_BRIDGE_INDEX", len(docs), len(indexed), flush=True)

    rank_file = next(p for p in INPUT.rglob("ranks.json") if p.parent.name == "local-window-retrieval")
    raw = rank_file.read_bytes()
    baseline_sha = sha256(raw).hexdigest()
    assert baseline_sha == json.loads(rank_file.with_name("metrics.json").read_bytes())["ranks_sha256"]
    baseline = json.loads(raw)
    result = {}
    for row in questions.itertuples():
        qid = row.Index
        background = baseline[qid]["background"]
        parsed = split(row.question,geographic=geographic) if not geographic or row.answer_format=="status" else None
        cutoff = np.datetime64(row.asked_at, "D")
        target = bridge = local = background
        aliases = 0
        places = 0
        eligible = False
        target_range = None
        if parsed:
            anchors, target_terms = map(terms, parsed)
            if geographic and CELEBRATION.search(parsed[1]):
                target_terms.update(terms("фестиваль ярмарка состоится пройдет перенесен отменен"))
            eligible = len(anchors - target_terms) >= 2 and len(target_terms - anchors) >= 2
            if eligible:
                target_sentence = parsed[1]
                start = row.question.rfind(target_sentence)
                assert start >= 0
                target_range = [start, start + len(target_sentence)]
                past = np.searchsorted(dates, cutoff, side="right")
                locality_start = None
                if locality and PLACE.search(row.question) and CELEBRATION.search(target_sentence):
                    locality_start = 0 if not CURRENT_PERIOD.search(row.question) else np.searchsorted(
                        dates,cutoff.astype("datetime64[Y]").astype("datetime64[D]"),side="left"
                    )
                a, b, aliases, c, places = retrieve(past,docs.text,anchors,target_terms,indexed,sizes,locality_start)
                target = replace_tail(background, ids[a].tolist())
                bridge = replace_tail(background, ids[b].tolist())
                local = replace_tail(background, ids[c].tolist()) if places else bridge
        ranks = dict(background=background, target=target, bridge=bridge)
        if locality:
            ranks["locality"] = local
        assert all(len(entry) == len(set(entry)) == 48 and all(published[p] <= cutoff for p in entry)
                   for entry in ranks.values())
        result[qid] = dict(**ranks, eligible=eligible, aliases=aliases, target_range=target_range)
        if locality:
            result[qid]["locality_names"] = places
    content = json.dumps(result, sort_keys=True).encode()
    (output / "ranks.json").write_bytes(content)
    reports, ci = measure(result, score.load_gold([str(data / "train.csv")]), groups)
    scope = {name: dict(eligible=sum(result[k]["eligible"] for k in subset.index),
                        with_aliases=sum(result[k]["aliases"] > 0 for k in subset.index))
             for name, subset in (("train", train), ("test", test))}
    if locality:
        for name,subset in (("train",train),("test",test)):
            scope[name]["with_locality"]=sum(result[k]["locality_names"]>0 for k in subset.index)
    report = dict(coverage=reports, paired_bridge_minus_target=ci, scope=scope, seed=3589,
                  ranks_sha256=sha256(content).hexdigest(), baseline_sha256=baseline_sha)
    (output / "metrics.json").write_text(json.dumps(report, indent=2))
    print("NTO_DESCRIPTOR_BRIDGE_RESULT", json.dumps(report["coverage"]["all"]), scope, flush=True)


if __name__ == "__main__":
    run()

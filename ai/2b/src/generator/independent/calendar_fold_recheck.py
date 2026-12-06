"""Recheck the calendar ranker on the three other story folds."""

from collections import Counter
import csv
from datetime import date
import io
from itertools import chain
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import torch

from calendar_pair_rank import INPUT, SEED, UNIT, labels, pairs, predict, read, terms, train_ranker


OUT = Path("/kaggle/working/calendar-fold-recheck")
UNITS = {**UNIT, "сут": "days", "сутки": "days", "суток": "days", "неделя": "weeks",
         "неделю": "weeks", "месяца": "months", "полных лет": "years"}


def published_only(text, published):
    yield published, 0, 0


def choose_pair(packet):
    if packet is None:
        return dict(answer="skip", evidence=[])
    features, values, evidence, _, ids = packet
    pair_features = features[:, -15:]
    strength = pair_features[:, 0] + pair_features[:, 1] + pair_features[:, 2]
    best = int(strength.argmax())
    return dict(answer=str(values[best]), evidence=list(dict.fromkeys([*evidence[best], *ids]))[:5])


def pair_predictions(packet):
    _, values, evidence, _, ids = packet
    for value, refs in zip(values, evidence):
        yield dict(answer=str(value), evidence=list(dict.fromkeys([*refs, *ids]))[:5])


def fit_pair_utility(pool, gold, score, synthetic=()):
    features, labels, weights = [], [], []
    real = ((packet, gold[key]) for key, packet in pool.items() if key in gold and packet is not None)
    for packet, expected in chain(real, synthetic):
        x, _, _, log_count, _ = packet
        # A question with many equivalent pairs should carry the same total weight.
        pair_weights = np.exp(-log_count)
        pair_weights *= expected["_w"] / pair_weights.sum()
        features.append(np.column_stack((x, log_count)))
        labels.extend(score.score_item(expected, pred)["s"] for pred in pair_predictions(packet))
        weights.extend(pair_weights)
    if not features:
        return None
    model = HistGradientBoostingRegressor(max_iter=100, learning_rate=.055, max_leaf_nodes=7,
                                          min_samples_leaf=65, l2_regularization=.6, random_state=SEED)
    with threadpool_limits(limits=2):
        return model.fit(np.concatenate(features), labels, sample_weight=np.asarray(weights) / np.mean(weights))


def predict_pair_utility(model, packet):
    if model is None or packet is None:
        return dict(answer="skip", evidence=[])
    features, _, _, log_count, _ = packet
    with threadpool_limits(limits=2):
        utility = model.predict(np.column_stack((features, log_count)))
    return list(pair_predictions(packet))[int(utility.argmax())]


def merge_pair_pools(pools):
    pairs_by_key = {}
    source_weights = Counter()
    answer_support = Counter()
    for arm, packet in enumerate(pools):
        if packet is None:
            continue
        features, values, evidence, _, ids = packet
        source_weights.update({pid: 1 / (4 + rank) for rank, pid in enumerate(ids)})
        answer_support.update(set(values.tolist()))
        seen_here = set()
        for value, refs, row in zip(values, evidence, features):
            key = int(value), refs
            semantic = len(row) == 62
            assert semantic or len(row) == 49
            if semantic:
                common = np.r_[row[:17], row[23:40], row[46:-1]]
                extra = np.r_[row[17:23], row[40:46], row[-1]]
            else:
                common = row
                extra = None
            item = pairs_by_key.setdefault(key, [common, extra, set()])
            if key not in seen_here:
                seen_here.add(key)
                item[2].add(arm)
            if item[1] is None and extra is not None:
                item[1] = extra
    if not pairs_by_key:
        return None

    counts = Counter(value for value, _ in pairs_by_key)
    features, values, evidence, log_count = [], [], [], []
    for (value, refs), (common, extra, arms) in pairs_by_key.items():
        features.append(np.r_[common, extra if extra is not None else np.zeros(13),
                              len(arms), answer_support[value], [arm in arms for arm in range(len(pools))]])
        values.append(value)
        evidence.append(refs)
        log_count.append(np.log(counts[value]))
    fallback = [pid for pid, _ in source_weights.most_common(5)]
    return np.asarray(features, dtype=np.float32), np.asarray(values), evidence, np.asarray(log_count, dtype=np.float32), fallback


def make_calendar_training(pool, gold, questions, posts, times):
    examples = []
    for key, packet in pool.items():
        if key not in gold or packet is None:
            continue
        row = questions[key]
        cutoff = date.fromisoformat(row.asked_at)
        refs = sorted((p for p in gold[key]["_G"] if times[p] <= cutoff), key=lambda p: (times[p], p))
        if len(refs) < 2 or times[refs[0]] == times[refs[-1]]:
            continue
        first, last = refs[0], refs[-1]
        titles = [re.split(r"\n+|(?<=[.!?])\s+", posts.at[p, "text"].strip(), maxsplit=1)[0][:150]
                  for p in (first, last)]
        if any(len(terms(title)) < 3 for title in titles):
            continue
        # Keep real distractors. Replace only the wording and the derived answer.
        original_ids = packet[-1]
        ids = list(dict.fromkeys([*original_ids[:22], first, last]))[:24]
        for unit, name in (("days", "дней"), ("weeks", "полных недель")):
            item = row._replace(unit=unit, question=f"Сколько {name} прошло между сообщениями {titles[0]} и {titles[1]}?")
            synthetic = pairs(item, ids, posts, times, (published_only, lambda _: titles))
            if synthetic is None:
                continue
            days = (times[last] - times[first]).days
            answer = str(days if unit == "days" else days // 7)
            if not any(value == int(answer) and set(citations) == {first, last}
                       for value, citations in zip(synthetic[1], synthetic[2])):
                continue
            label = {**gold[key], "answer": answer, "_G": [first, last], "_w": .30 * gold[key]["_w"]}
            examples.append((synthetic, label))
    return examples


def role_vectors(target, events):
    from transformers import AutoModel, AutoTokenizer

    weight_dir = next(INPUT.rglob("e5-fp16"))
    tokenizer = AutoTokenizer.from_pretrained(weight_dir, local_files_only=True)
    model = AutoModel.from_pretrained(weight_dir, local_files_only=True).eval()
    ordered = list(target.items())
    encoded = {}
    with torch.inference_mode():
        for start in range(0, len(ordered), 12):
            batch = ordered[start:start + 12]
            prompts = ["query: " + scope for _, row in batch for scope in events(row.question)]
            data = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=192)
            mask = data.attention_mask[:, :, None]
            tokens = model(**data).last_hidden_state
            vectors = torch.nn.functional.normalize((tokens * mask).sum(1) / mask.sum(1), dim=1).numpy()
            for idx, (pos, _) in enumerate(batch):
                encoded[pos] = vectors[2 * idx:2 * idx + 2]
    return encoded


def story_splits(public, groups, exclude_previous):
    if not exclude_previous:
        for fold, (fit, held) in enumerate(GroupKFold(4).split(public, groups=groups)):
            if fold:
                yield fold, fit, held
        return
    with zipfile.ZipFile(next(INPUT.rglob("isolated-readers.zip"))) as bundle:
        previous = read(io.BytesIO(bundle.read("reference/2b/data/test.csv")))
    previous_groups = set(groups.loc[previous.index])
    reserved = np.flatnonzero(groups.isin(previous_groups))
    available = np.flatnonzero(~groups.isin(previous_groups))
    assert len(reserved) == 200 and len(available) == 600
    split = GroupKFold(3).split(public.iloc[available], groups=groups.iloc[available])
    for fold, (fit, held) in enumerate(split, start=1):
        yield fold, np.r_[available[fit], reserved], available[held]


def run(semantic_search=False, exclude_previous=False, utilities=False, synthetic=False, merge=False, pointer=False):
    suffix = "calendar-fold-strict" if exclude_previous else "calendar-fold-semantic"
    if synthetic:
        suffix = "calendar-synthetic"
    if merge:
        suffix = "calendar-pool-union"
    if pointer:
        from calendar_endpoint_pointer import fit_endpoint_pointer, point_to_endpoints

        assert merge and semantic_search
        suffix = "calendar-endpoint-pointer"
    output = OUT.with_name(suffix) if semantic_search or exclude_previous else OUT
    output.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    sys.path[:0] = [str(data), str(next(INPUT.rglob("quantities.py")).parent),
                    str(next(INPUT.rglob("compact_pointer.py")).parent)]
    import score
    from quantities import dates
    from compact_pointer import events

    questions = read(data / "train.csv")
    groups = read(data / "train_groups.csv")["group"].loc[questions.index]
    public = questions[["question", "answer_format", "unit", "asked_at"]]
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"]).set_index("post_id")
    post_ids = posts.index.to_numpy()
    stamps = pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
    times = {key: date.fromisoformat(str(value)) for key, value in posts.date.items()}
    vectors = np.load(next(INPUT.rglob("archive-vectors.npy")), mmap_mode="r")
    assert len(vectors) == len(posts) + len(questions)
    torch.set_num_threads(2)

    target = {}
    for pos, row in enumerate(public.itertuples()):
        unit = UNITS.get(row.unit.lower().strip())
        if row.answer_format == "number" and unit:
            target[pos] = row._replace(unit=unit)
    packets = {name: {} for name in ("publication", "role-retrieval", "event-text")}
    if semantic_search:
        packets.update({"semantic-retrieval": {}, "semantic-endpoints": {}})
    roles = role_vectors(target, events) if semantic_search else {}
    positions = list(target)
    with threadpool_limits(limits=3):
        for start in range(0, len(positions), 16):
            batch = positions[start:start + 16]
            cos = vectors[batch] @ vectors[len(questions):].T
            for pos, similarity in zip(batch, cos):
                row = target[pos]
                similarity[stamps > np.datetime64(row.asked_at)] = -np.inf
                first = np.argpartition(-similarity, 127)[:128]
                first = first[np.lexsort((first, -similarity[first]))]
                first = first[np.isfinite(similarity[first])]
                raw = post_ids[first[:24]].tolist()
                left, right = map(terms, events(row.question))
                words = [terms(posts.at[pid, "text"][:1500]) for pid in post_ids[first]]
                ranked = []
                for part in (left, right):
                    overlap = np.asarray([len(part & word) / max(1, len(part)) for word in words])
                    order = np.argsort(-(similarity[first] + .10 * overlap), kind="stable")[:10]
                    ranked.append(post_ids[first[order]].tolist())
                interleaved = [pid for pair in zip(*ranked) for pid in pair]
                expanded = list(dict.fromkeys([*raw[:6], *interleaved, *raw]))[:24]
                for name, ids, extract in (("publication", raw, published_only),
                                            ("role-retrieval", expanded, published_only),
                                            ("event-text", expanded, dates)):
                    packets[name][row.Index] = pairs(row, ids, posts, times, (extract, events))
                if semantic_search:
                    endpoints = roles[pos] @ vectors[len(questions):].T
                    combined = .35 * similarity + .65 * endpoints
                    heads = np.argpartition(-combined, 11, axis=1)[:, :12]
                    heads = [idx[np.lexsort((idx, -combined[side, idx]))] for side, idx in enumerate(heads)]
                    balanced = [pid for pair in zip(*heads) for pid in pair]
                    selected = list(dict.fromkeys([*first[:6], *balanced, *first]))[:24]
                    selected = [j for j in selected if np.isfinite(similarity[j])]
                    ids = post_ids[selected].tolist()
                    similarities = {post_ids[j]: np.r_[endpoints[:, j], similarity[j]] for j in selected}
                    packets["semantic-retrieval"][row.Index] = pairs(row, ids, posts, times, (published_only, events))
                    packets["semantic-endpoints"][row.Index] = pairs(row, ids, posts, times,
                                                                     (published_only, events), similarities)
    print("Calendar packets", len(target), flush=True)

    if merge:
        components = tuple(packets.values())
        packets["union"] = {row.Index: merge_pair_pools([pool[row.Index] for pool in components])
                            for row in target.values()}
    utility_sets = [name for name in ("publication", "semantic-endpoints", "union") if utilities and name in packets]
    methods = ("lexical-control", *packets, *(f"{name}-utility" for name in utility_sets))
    if synthetic:
        methods = (*methods, "calendar-augmentation")
    if pointer:
        methods = (*methods, "two-endpoints", "supervised-endpoints")
    target_rows = {row.Index: row for row in target.values()}
    records = {name: [] for name in methods}
    for fold, fit, held in story_splits(public, groups, exclude_previous):
        assert set(groups.iloc[fit]).isdisjoint(groups.iloc[held])
        fit_keys = set(questions.index[fit])
        held_keys = [questions.index[i] for i in held if i in target]
        with TemporaryDirectory() as temp:
            fit_path = Path(temp) / "train.csv"
            questions.iloc[fit].reset_index().to_csv(fit_path, index=False)
            train_gold = {item["id"]: item for item in score.load_gold([str(fit_path)])}
        assert fit_keys == set(train_gold)

        for key in held_keys:
            records["lexical-control"].append((fold, key, choose_pair(packets["publication"][key])))
        for name, pool in packets.items():
            y = {key: tag for key in pool if key in train_gold
                 if (tag := labels(pool[key], train_gold[key], score)) is not None}
            weight = {key: float(np.sqrt(train_gold[key]["_w"])) for key in y}
            print(fold, name, len(y), len(held_keys), flush=True)
            model = train_ranker(list(y), pool, y, weight, SEED) if y else None
            for key in held_keys:
                prediction = predict(model, pool[key], "skip") if model is not None else None
                records[name].append((fold, key, prediction[0] if prediction else dict(answer="skip", evidence=[])))
            if name in utility_sets:
                utility = fit_pair_utility(pool, train_gold, score)
                for key in held_keys:
                    records[f"{name}-utility"].append((fold, key, predict_pair_utility(utility, pool[key])))
            if name == "union" and pointer:
                for method, aux in (("two-endpoints", False), ("supervised-endpoints", True)):
                    predictor = fit_endpoint_pointer(pool, y, SEED, endpoint_loss=aux)
                    for key in held_keys:
                        records[method].append((fold, key, point_to_endpoints(predictor, pool[key])))
        if synthetic:
            pool = packets["publication"]
            extra = make_calendar_training(pool, train_gold, target_rows, posts, times)
            print(fold, "synthetic calendar questions", len(extra), flush=True)
            model = fit_pair_utility(pool, train_gold, score, synthetic=extra)
            for key in held_keys:
                records["calendar-augmentation"].append((fold, key, predict_pair_utility(model, pool[key])))

    gold = {item["id"]: item for item in score.load_gold([str(data / "train.csv")])}
    metrics = {}
    for method, matches in records.items():
        with (output / f"{method}.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["fold", "qid", "answer", "evidence"])
            for fold, key, row in matches:
                assert all(times[pid] <= date.fromisoformat(public.at[key, "asked_at"]) for pid in row["evidence"])
                writer.writerow([fold, key, row["answer"], " ".join(map(str, row["evidence"]))])
        graded = [score.score_item(gold[key], pred) for _, key, pred in matches]
        result = score.summarize(graded)
        metrics[method] = dict(S_raw=result["S_raw"], n=len(graded),
                               correct=sum(row["a"] > 0 for row in graded),
                               grounded_correct=sum(row["a"] == 1 for row in graded),
                               per_fold={fold: sum(row["a"] > 0 for row, item in zip(graded, matches) if item[0] == fold)
                                         for fold in (1, 2, 3)})
        if method in packets:
            facts = [labels(packets[method][key], gold[key], score) for _, key, _ in matches]
            metrics[method].update(
                contains_correct=sum(x is not None for x in facts),
                contains_grounded=sum(x is not None and bool(x.max() >= .35) for x in facts),
            )
            diagnostics = {key: {"answer_in_pool": tags is not None,
                                 "grounded_answer_in_pool": tags is not None and bool(tags.max() >= .35)}
                           for (_, key, _), tags in zip(matches, facts)}
            (output / f"{method}-coverage.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics, flush=True)


if __name__ == "__main__":
    run(semantic_search="--semantic" in sys.argv, exclude_previous="--exclude-previous" in sys.argv,
        utilities="--utilities" in sys.argv, synthetic="--synthetic" in sys.argv, merge="--merge" in sys.argv,
        pointer="--pointer" in sys.argv)

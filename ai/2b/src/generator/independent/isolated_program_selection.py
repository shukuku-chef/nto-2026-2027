"""Fit numerical program selection on the 600-question development split."""

from collections import Counter
from datetime import date
import io
from itertools import zip_longest
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import NamedTuple
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/isolated-program-selection")
READERS = ("grounded-support", "timeline", "quantities", "clauses", "program")
UNITS = re.compile(r"руб|тонн|километр|метр|пассажир|человек|квадрат|процент|%")
CUES = [re.compile(x) for x in (
    r"разниц|насколько|на сколько", r"сумма|вместе|суммар", r"во сколько раз|отношени",
    r"процент|дол[яиюе]", r"между|прошл|спустя|интервал", r"перв|послед|раньш|позже",
    r"по сравнению|больше|меньше|дороже|дешевле",
)]


class AllAnswers:
    def __contains__(self, _answer):
        return True


class Program(NamedTuple):
    prediction: dict
    basic: np.ndarray
    local: np.ndarray
    sources: tuple
    snippets: tuple
    operator: int


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def question_roles(question):
    between = re.search(r"\bмежду\s+(.+?)\s+и\s+(.+?)[?]?$", question, re.I)
    if between:
        return between.group(1), between.group(2)
    parts = re.split(r"\b(?:чем|по сравнению с|до|после)\b", question, maxsplit=1, flags=re.I)
    if len(parts) == 1 or min(len(part.split()) for part in parts) < 3:
        return question, question
    return tuple(parts)


def programs(row, source, posts, times, candidates, words, score, ballot):
    entries = [(posts[p], times[p]) for p in source]
    values, features = candidates(row, entries, rich=True)
    derivations = candidates(row, entries, trace_keys=AllAnswers(), rich=True)
    whole = words(row.question)
    spans = re.split(r"\b(?:чем|по сравнению с|между|до|после)\b", row.question, maxsplit=1)
    roles = [words(span) for span in spans]
    if len(roles) == 1:
        roles = [roles[0], roles[0]]
    supporting = Counter(value for value, valid in ballot if valid)
    question_cues = [bool(pattern.search(row.question.lower())) for pattern in CUES]
    unit_matches = UNITS.findall(row.unit.lower())
    bank = []
    windows = {}
    for candidate, x in zip(values, features):
        value, valid = score.norm(candidate, "number")
        if not valid:
            continue
        agreement = supporting[value]
        for op, lead, start, first, back, end, second in derivations.get(candidate, ()):
            operands = []
            refs = []
            for idx, pos in ((lead, start), (back, end)):
                if idx == len(source):
                    operands.append(("", set()))
                    continue
                pid = source[idx]
                if (pid, pos) not in windows:
                    text = posts[pid][max(0, pos - 80):pos + 80].lower()
                    windows[pid, pos] = (text, words(text))
                operands.append(windows[pid, pos])
                refs.append(pid)
            if not refs:
                continue
            left, right = (tokens for _, tokens in operands)
            proof = list(dict.fromkeys([*refs, *source]))[:5]
            local = [
                len(whole & left), len(whole & right), len(roles[0] & left),
                len(roles[1] & right), len(roles[0] & right), len(roles[1] & left),
                any(u in operands[0][0] for u in unit_matches), any(u in operands[1][0] for u in unit_matches),
                lead, back, lead == back, first == second, agreement,
            ]
            bank.append(Program(dict(answer=candidate, evidence=proof),
                                np.asarray([*x, *question_cues, *(op == i for i in range(20))], dtype=np.float32),
                                np.asarray(local, dtype=np.float32), tuple(dict.fromkeys(refs)),
                                tuple(text for text, _ in operands), op))
    return bank


def encode_fragments(phrases):
    import torch
    from transformers import AutoModel, AutoTokenizer

    weights = next(INPUT.rglob("e5-fp16"))
    tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
    model = AutoModel.from_pretrained(weights, local_files_only=True).eval()
    torch.set_num_threads(3)
    order = sorted(range(len(phrases)), key=lambda idx: len(phrases[idx]))
    embeddings = np.empty((len(phrases), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(order), 48):
            ids = order[start:start + 48]
            inp = tokenizer([phrases[i] for i in ids], return_tensors="pt",
                            truncation=True, max_length=80, padding=True)
            mask = inp.attention_mask[:, :, None]
            tokens = model(**inp).last_hidden_state
            pooled = (tokens * mask).sum(1) / mask.sum(1)
            embeddings[ids] = torch.nn.functional.normalize(pooled, dim=1).numpy()
            if start % 960 == 0:
                print("Encoded fragments", start + len(ids), "of", len(order), flush=True)
    return dict(zip(phrases, embeddings))


def match_fragments(bank, questions):
    query = {key: tuple("query: " + s for s in (*question_roles(questions[key]), questions[key])) for key in bank}
    phrases = dict.fromkeys(p for triplet in query.values() for p in triplet)
    phrases.update(dict.fromkeys("passage: " + text
                                 for options in bank.values() for row in options for text in row.snippets if text))
    vectors = encode_fragments(list(phrases))
    missing = np.zeros_like(next(iter(vectors.values())))
    result = {}
    for key, options in bank.items():
        qs = np.asarray([vectors[text] for text in query[key]])
        a = np.asarray([vectors.get("passage: " + row.snippets[0], missing) for row in options]) @ qs.T
        b = np.asarray([vectors.get("passage: " + row.snippets[1], missing) for row in options]) @ qs.T
        aligned = a[:, 0] + b[:, 1]
        swapped = a[:, 1] + b[:, 0]
        result[key] = np.column_stack((a, b, aligned, swapped, aligned - swapped,
                                       np.maximum(aligned, swapped), np.minimum(a[:, 2], b[:, 2])))
    return result


def listwise_selection(bank, fit_gold, held, shadow, score, semantic=None, name="listwise", proof_details=None):
    import torch
    from torch import nn
    from sklearn.preprocessing import StandardScaler

    def unpack(key, options):
        x = np.asarray([np.r_[row.basic, row.local] for row in options], dtype=np.float32)
        if semantic is not None:
            x = np.c_[x, semantic[key]]
        count = Counter(row.prediction["answer"] for row in options)
        log_duplicate = np.log(np.asarray([count[row.prediction["answer"]] for row in options], dtype=np.float32))
        return x, torch.from_numpy(log_duplicate)

    fit = {}
    for key, options in bank.items():
        if key not in fit_gold:
            continue
        item = fit_gold[key]
        gold, _ = score.norm(item["answer"], "number")
        allowed = set(item["_G"])
        weights = []
        for row in options:
            value, valid = score.norm(row.prediction["answer"], "number")
            source = set(row.sources)
            proof = 1. if source and source <= allowed else .35 if source & allowed else .10
            operation_matches = row.operator == item.get("program_op", row.operator)
            weights.append(proof if valid and operation_matches and score.correct(value, gold, "number") else 0.)
        if any(weights):
            x, duplicates = unpack(key, options)
            fit[key] = (x, duplicates, torch.tensor(weights, dtype=torch.float32))
    if not fit:
        return {f"{name}-direct": shadow.copy(), f"{name}-guarded": shadow.copy()}
    scaler = StandardScaler()
    for x, _, _ in fit.values():
        scaler.partial_fit(x)
    tr = {key: (torch.from_numpy(scaler.transform(x)), dup, y) for key, (x, dup, y) in fit.items()}
    torch.manual_seed(42)
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    model = nn.Sequential(nn.Linear(scaler.n_features_in_, 40), nn.Tanh(), nn.Linear(40, 1))
    optim = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.10)
    for _ in range(14):
        keys = rng.permutation(list(tr))
        for start in range(0, len(keys), 10):
            losses = []
            for key in keys[start:start + 10]:
                x, dup, weights = tr[key]
                logits = model(x).flatten() - dup
                valid = weights > 0
                loss = torch.logsumexp(logits, dim=0) - torch.logsumexp(logits[valid] + weights[valid].log(), dim=0)
                losses.append(loss * np.sqrt(fit_gold[key]["_w"]))
            optim.zero_grad(set_to_none=True)
            torch.stack(losses).mean().backward()
            optim.step()

    direct, guarded = shadow.copy(), shadow.copy()
    with torch.inference_mode():
        for key in held.index.intersection(bank):
            options = bank[key]
            x, dup = unpack(key, options)
            scores = model(torch.from_numpy(scaler.transform(x))).flatten()
            probability = torch.softmax(scores - dup, dim=0).tolist()
            answer_mass = Counter()
            best = {}
            for i, row in enumerate(options):
                answer = row.prediction["answer"]
                answer_mass[answer] += probability[i]
                prev = best.get(answer)
                if prev is None or scores[i] > scores[prev]:
                    best[answer] = i
            best_two = answer_mass.most_common(2)
            answer, probability = best_two[0]
            second = best_two[1][1] if len(best_two) > 1 else 0
            offer = options[best[answer]].prediction
            pred = (answer, " ".join(map(str, offer["evidence"])))
            direct.loc[key] = pred
            if probability >= .65 and probability - second >= .35:
                guarded.loc[key] = pred
            if proof_details is not None:
                details = options[best[answer]]
                proof_details[key] = dict(prediction=offer, confidence=probability, rival=second,
                                          answer_mass=dict(answer_mass), sources=details.sources,
                                          operator=details.operator, local=details.local)
    return {f"{name}-direct": direct, f"{name}-guarded": guarded}


def augmented_programs(fit_groups, held_groups, times, candidates, words, score):
    root = next(INPUT.rglob("constructed.jsonl")).parent
    bank, labels = {}, {}
    operation = {"difference": 11, "sum": 12}
    for path in (root / "constructed.jsonl", root / "train.jsonl"):
        for line in path.read_text().splitlines():
            sample = json.loads(line)
            group = sample["story_group"]
            assert group in fit_groups and group not in held_groups
            sources = list(map(int, sample["evidence"]))
            passages = {int(key): text for key, text in sample["passages"].items()}
            assert set(sources) == set(passages)
            if "source_spans" in sample:
                context = [" ".join(re.findall(r"[а-яё]{3,}", text.lower())) for text in passages.values()]
                if any(sum(text.count(span["anchor"]) for text in context) != 1
                       for span in sample["source_spans"]):
                    continue
            key = f"synthetic-{len(bank)}"
            row = SimpleNamespace(question=sample["question"], unit=sample["unit"], answer_format="number",
                                  asked_at=max(times[pid] for pid in sources).isoformat())
            bank[key] = programs(row, sources, passages, times, candidates, words, score, [])
            labels[key] = dict(answer=sample["answer"], _G=sources, _w=.30, program_op=operation[sample["op"]])
    return bank, labels


def program_coverage(bank, gold, score):
    correct = grounded = with_source = complete = questions = 0
    for key in bank.keys() & gold.keys():
        questions += 1
        item = gold[key]
        expected, _ = score.norm(item["answer"], "number")
        allowed = set(item["_G"])
        matching = [row for row in bank[key]
                    if score.correct(score.norm(row.prediction["answer"], "number")[0], expected, "number")]
        correct += bool(matching)
        grounded += any(allowed.intersection(row.prediction["evidence"]) for row in matching)
        with_source += any(allowed.intersection(row.sources) for row in matching)
        complete += any(row.sources and set(row.sources) <= allowed for row in matching)
    return dict(candidates=questions, contains_correct=correct, contains_grounded=grounded,
                contains_correct_with_operand_source=with_source, contains_correct_with_all_operand_sources=complete)


def run(listwise=False, semantic=False, augmentation=False, retrieval=False, lexical=False, gate=False):
    assert not semantic or listwise
    output = OUT.with_name("isolated-listwise-program") if listwise else OUT
    if semantic:
        output = OUT.with_name("isolated-program-semantic")
    if augmentation:
        output = OUT.with_name("isolated-program-augmentation")
    if retrieval:
        output = OUT.with_name("isolated-operand-retrieval")
    if lexical:
        output = OUT.with_name("isolated-lexical-operands")
    if gate:
        output = OUT.with_name("isolated-program-gate")
    output.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    sys.path[:0] = [str(data), str(next(INPUT.rglob("quantities.py")).parent)]
    import score
    import submission
    from quantities import candidates, words

    with zipfile.ZipFile(next(INPUT.rglob("isolated-readers.zip"))) as bundle:
        train_bytes, held_bytes = [bundle.read("reference/2b/data/" + p) for p in ("train.csv", "test.csv")]
        train, held = read(io.BytesIO(train_bytes)), read(io.BytesIO(held_bytes))
        outputs = {suffix: [read(io.BytesIO(bundle.read(f"reference/2b/overnight/{name}{suffix}.csv")))
                            for name in READERS] for suffix in ("-oof", "")}
    groups = read(data / "train_groups.csv")["group"]
    assert len(train) == 600 and len(held) == 200 and "answer" not in held.columns
    assert set(groups.loc[train.index]).isdisjoint(groups.loc[held.index])
    assert all(set(table.index) == set(rows.index)
               for rows, suffix in ((train, "-oof"), (held, "")) for table in outputs[suffix])
    (output / "held-questions.csv").write_bytes(held_bytes)
    with TemporaryDirectory() as temp:
        path = Path(temp) / "train.csv"
        path.write_bytes(train_bytes)
        fit_gold = {item["id"]: item for item in score.load_gold([str(path)])}
    corpus = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"]).set_index("post_id")
    times = {key: date.fromisoformat(str(value)) for key, value in corpus.date.items()}
    posts = corpus.text.to_dict()
    shadow = read(next(INPUT.rglob("shadow-trained.csv"))).loc[held.index]
    bank, rows_by_key, sources_by_key, ballots = {}, {}, {}, {}
    for rows, suffix in ((train, "-oof"), (held, "")):
        for row in rows.itertuples():
            if row.answer_format != "number":
                continue
            citations = [table.at[row.Index, "evidence"].split() for table in outputs[suffix]]
            sources = dict.fromkeys(int(pid) for block in zip_longest(*citations) for pid in block if pid)
            cutoff = date.fromisoformat(row.asked_at)
            sources = [pid for pid in sources if times[pid] <= cutoff][:16]
            ballot = [score.norm(table.at[row.Index, "answer"], "number") for table in outputs[suffix]]
            rows_by_key[row.Index], sources_by_key[row.Index], ballots[row.Index] = row, sources, ballot
            latest = programs(row, sources, posts, times, candidates, words, score, ballot)
            if latest:
                bank[row.Index] = latest
    print("Program bank", len(bank), sum(len(rows) for rows in bank.values()), flush=True)

    variants = {}
    for name in (() if retrieval or lexical or gate else ("control", "operands")):
        features, target, weights = [], [], []
        def features_for(program):
            return np.r_[program.basic, program.local] if name == "operands" else program.basic
        for key in train.index.intersection(bank):
            current = bank[key]
            tally = Counter(row.prediction["answer"] for row in current)
            for offer in current:
                features.append(features_for(offer))
                target.append(score.score_item(fit_gold[key], offer.prediction)["s"])
                weights.append(fit_gold[key]["_w"] / (tally[offer.prediction["answer"]] * len(tally)))
        predictor = HistGradientBoostingRegressor(max_iter=110, learning_rate=.055, max_leaf_nodes=15,
                                                  min_samples_leaf=65, l2_regularization=1.2, random_state=42)
        direct, guarded = shadow.copy(), shadow.copy()
        with threadpool_limits(limits=2):
            predictor.fit(features, target, sample_weight=np.asarray(weights) / np.mean(weights))
            for key in held.index.intersection(bank):
                options = bank[key]
                quality = predictor.predict([features_for(option) for option in options])
                best = int(quality.argmax())
                offer = options[best].prediction
                predicted = (offer["answer"], " ".join(map(str, offer["evidence"])))
                direct.loc[key] = predicted
                if quality[best] >= .72:
                    guarded.loc[key] = predicted
        variants[f"{name}-direct"] = direct
        variants[f"{name}-guarded"] = guarded
    if listwise or retrieval or lexical or gate:
        details = {} if gate else None
        variants.update(listwise_selection(bank, fit_gold, held, shadow, score, proof_details=details))
    if gate:
        from isolated_program_gate import guarded_program_gate

        anchors = outputs["-oof"][:3]
        variants.update(guarded_program_gate(bank, fit_gold, train, held, groups, anchors, shadow,
                                             ballots, score, details, listwise_selection))
    if semantic:
        questions = pd.concat([train.question, held.question]).to_dict()
        features = match_fragments(bank, questions)
        variants.update(listwise_selection(bank, fit_gold, held, shadow, score, features, name="semantic"))
    if augmentation:
        new_bank, new_labels = augmented_programs(set(groups.loc[train.index]), set(groups.loc[held.index]),
                                                   times, candidates, words, score)
        usable = 0
        for key, rows in new_bank.items():
            item = new_labels[key]
            target, _ = score.norm(item["answer"], "number")
            usable += any(row.operator == item["program_op"] and
                          score.correct(score.norm(row.prediction["answer"], "number")[0], target, "number")
                          for row in rows)
        print("Synthetic candidate coverage", usable, "of", len(new_bank), flush=True)
        variants.update(listwise_selection({**bank, **new_bank}, {**fit_gold, **new_labels}, held, shadow,
                                           score, name="augmented"))
    other_banks = {}
    if retrieval or lexical:
        from operand_retrieval import lexical_operands, prospect_sources

        if lexical:
            retrievals = lexical_operands(corpus, rows_by_key, sources_by_key, question_roles)
        else:
            retrievals = prospect_sources(INPUT, data, corpus, rows_by_key, sources_by_key,
                                          question_roles, encode_fragments)
        for name, sources in retrievals.items():
            generated = {key: programs(rows_by_key[key], docs, posts, times, candidates, words, score, ballots[key])
                         for key, docs in sources.items()}
            other_banks[name] = {key: rows for key, rows in generated.items() if rows}
            variants.update(listwise_selection(other_banks[name], fit_gold, held, shadow, score, name=name))
    gold = {item["id"]: item for item in score.load_gold([str(data / "train.csv")]) if item["id"] in held.index}
    metrics = {**program_coverage(bank, gold, score), "variants": {}}
    if retrieval or lexical:
        metrics["retrieval_coverage"] = {name: program_coverage(pool, gold, score) for name, pool in other_banks.items()}
    if augmentation:
        metrics.update(synthetic_candidates=len(new_bank), synthetic_usable=usable)
    for name, result in {"shadow": shadow, **variants}.items():
        path = output / f"{name}.csv"
        result.to_csv(path)
        assert not submission.validate_rows(submission.read_csv(path, ["qid", "answer", "evidence"], exact=True),
            submission.read_csv(output / "held-questions.csv", ["qid", "answer_format"]), set(posts))
        assert all(times[int(pid)] <= date.fromisoformat(held.at[key, "asked_at"])
                   for key, row in result.iterrows() for pid in row.evidence.split())
        grades = {key: score.score_item(item, dict(answer=result.at[key, "answer"],
                                                  evidence=result.at[key, "evidence"].split()))
                  for key, item in gold.items()}
        numeric = [r for key, r in grades.items() if gold[key]["answer_format"] == "number"]
        metrics["variants"][name] = dict(S=score.total(list(grades.values())), numeric=score.total(numeric),
            exact=sum(x["a"] > 0 for x in numeric), changes=int((result != shadow).any(axis=1).sum()))
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics, flush=True)


if __name__ == "__main__":
    run(listwise="--listwise" in sys.argv, semantic="--semantic" in sys.argv,
        augmentation="--augmentation" in sys.argv, retrieval="--retrieval" in sys.argv,
        lexical="--lexical" in sys.argv, gate="--gate" in sys.argv)

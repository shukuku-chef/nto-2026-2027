"""Find an early publication that supports the specific claim in a date question."""

from collections import Counter
from hashlib import sha256
import json
from math import log, sqrt
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from nltk.stem.snowball import RussianStemmer

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/first-report-claim")
BUDGET = 24
FIRST = re.compile(
    r"\bвпервые\s+(?:(?:в архиве|в новостях)\s+)?"
    r"(?:сообщ\w*|напис\w*|рассказ\w*|опубликов\w*|"
    r"появ\w*\s+(?:сообщ\w*|предлож\w*|публикац\w*))\b"
    r"|\bперв\w*\s+(?:сообщени\w*|упоминани\w*|публикаци\w*)\b"
)
WHEN = re.compile(r"^(?:когда|в какой день|в какую дату|какого числа)\b")
WORD = re.compile(r"[а-яa-z]{3,}")
SENTENCE = re.compile(r"(?<=[.!?…])\s+|\n+")
PERCENT = re.compile(r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(?:%|процент\w*)")
PLAN = re.compile(
    r"\b(?:план\w*|намер\w*|предлага\w*|предлож\w*|"
    r"собира(?:ется|ются)|хоч(?:ет|ут)|решили|решено|"
    r"намеч\w*|готовятся|предстоит|может|могут|должн\w*|"
    r"буд(?:ет|ут)|появится|появятся|откро\w*(?:ет|ют|ется|ются)|"
    r"закро\w*(?:ет|ют|ется|ются)|постро\w*(?:ит|ят|ится|ятся)|"
    r"начн\w*(?:ет|ут|ется|утся)|запуст\w*(?:ит|ят)|"
    r"стан(?:ет|ут)|проложат|разместится|попадет)\b"
)
STOP = set(
    "когда какой кто что это того после перед текущего впервые архиве новостях "
    "опубликовали написали сообщили рассказали данный будет будут году этом "
    "может станет хотят планах решили появилась своем также самого "
    "именно котором такой новой новый новое здесь там".split()
)
STEM = RussianStemmer().stem


def normalize(text):
    return text.lower().replace("ё", "е")


def topic(text):
    return {STEM(word) for word in WORD.findall(text) if word not in STOP}


def claim(question):
    text = normalize(question)
    report = FIRST.search(text)
    if not WHEN.search(text) or report is None:
        return None
    return text[report.end():].lstrip(" ,:")


def windows(article):
    sentences = [sentence for sentence in SENTENCE.split(article) if sentence.strip()]
    for size in (1, 2):
        for start in range(len(sentences) - size + 1):
            fragment = " ".join(sentences[start:start + size])
            if len(fragment) <= 520:
                yield fragment
            elif size == 1:
                parts = fragment.split()
                for current in range(0, len(parts), 22):
                    yield " ".join(parts[current:current + 42])


def numbers(text):
    return {number.replace(",", ".") for number in PERCENT.findall(text)}


def article_fit(fragments, weights, required, is_plan):
    total = sum(weights.values())
    plain = typed = 0.0
    for fragment, words in fragments:
        overlap = words & weights.keys()
        if len(overlap) < 2:
            continue
        similarity = sum(weights[word] for word in sorted(overlap)) / total
        similarity /= 1 + len(words) / 160
        plain = max(plain, similarity)
        if required <= numbers(fragment) and (not is_plan or PLAN.search(fragment)):
            typed = max(typed, similarity)
    return plain, typed


def earliest(hits):
    if not hits:
        return None
    best = max(item[1] for item in hits)
    eligible = [item for item in hits if item[1] >= max(0.23, best - 0.09)]
    return min(eligible, default=None, key=lambda item: (item[0], -item[1], item[2]))


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def ranking(folder, digest_key):
    path = next(p for p in INPUT.rglob("ranks.json") if p.parent.name == folder)
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == json.loads(path.with_name("metrics.json").read_bytes())[digest_key]
    return json.loads(raw)


def grouped_ci(before, after, groups):
    frame = pd.DataFrame(
        [(groups.at[k], r["w"], r["w"] * (after[k]["s"] - r["s"]))
         for k, r in before.items()],
        columns=["group", "weight", "gain"],
    ).groupby("group").sum().to_numpy()
    samples = np.random.default_rng(42).integers(len(frame), size=(4000, len(frame)))
    weight, gain = frame[samples].sum(axis=1).T
    return np.quantile(100 * gain / weight, [0.025, 0.975]).tolist()


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    story = next(INPUT.rglob("independent-story-ranks.json")).parent
    sys.path.insert(0, str(data))
    import score
    import submission

    views = {
        "adapted": (ranking("contrastive-retrieval", "sha256"), "adapted"),
        "background": (ranking("local-window-retrieval", "ranks_sha256"), "background"),
    }
    train, test = [read(data / f"{part}.csv") for part in ("train", "test")]
    groups = read(data / "train_groups.csv")["group"]
    questions = pd.concat([train, test]).drop(columns=["answer", "evidence", "level"])
    archive = pd.concat([read(story / f"pool-followup{suffix}.csv") for suffix in ("-oof", "")])
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"]).set_index("post_id")
    days = posts.date.astype(str).str[:10]
    labels = ("plain-adapted", "typed-adapted", "plain-background", "typed-background", "agreement-earlier")
    arms = {label: archive.copy() for label in labels}
    candidates = {}
    for row in questions.itertuples():
        qid = row.Index
        text = claim(row.question) if row.answer_format == "date" else None
        if not text or len(query := topic(text)) < 2:
            continue
        required, is_plan = numbers(text), bool(PLAN.search(text))
        ordered = {name: list(dict.fromkeys(int(pid) for pid in ranks[qid][key]))[:BUDGET]
                   for name, (ranks, key) in views.items()}
        ids = set().union(*ordered.values())
        assert all(days.at[pid] <= row.asked_at for pid in ids)
        documents = {}
        frequency = Counter()
        for pid in ids:
            parts = [(fragment, topic(fragment)) for fragment in windows(normalize(posts.at[pid, "text"]))]
            documents[pid] = parts
            frequency.update(set().union(*(words for _, words in parts)))
        weights = {word: 1 + log((len(ids) + 1) / (frequency[word] + 1)) for word in sorted(query)}
        found = {pid: article_fit(parts, weights, required, is_plan) for pid, parts in documents.items()}
        results = {}
        for name, ids_view in ordered.items():
            for kind, offset in (("plain", 0), ("typed", 1)):
                label = f"{kind}-{name}"
                hits = [(days.at[pid], found[pid][offset] + 0.07 / sqrt(rank), pid)
                        for rank, pid in enumerate(ids_view, 1) if found[pid][offset] > 0]
                results[label] = earliest(hits)
        first, second = [results[label] for label in ("typed-adapted", "typed-background")]
        original = archive.at[qid, "answer"]
        for label, item in results.items():
            if item:
                day, _, pid = item
                arms[label].loc[qid] = day, str(pid)
        if first and second and first[0] == second[0] and min(first[1], second[1]) >= 0.38:
            day = first[0]
            is_date = re.fullmatch(r"\d{4}-\d{2}-\d{2}", original)
            if is_date and day < original:
                proofs = " ".join(map(str, sorted({first[2], second[2]})))
                arms["agreement-earlier"].loc[qid] = day, proofs
                results["agreement-earlier"] = [day, proofs]
        candidates[qid] = dict(plan=is_plan, percent=sorted(required), views=ordered, results=results)

    raw = json.dumps(candidates, sort_keys=True).encode()
    (OUT / "candidates.json").write_bytes(raw)
    gold = {item["id"]: item for item in score.load_gold([str(data / "train.csv")])}
    report = {
        "train_scope": sum(k in train.index for k in candidates),
        "test_scope": sum(k in test.index for k in candidates),
        "candidates_sha256": sha256(raw).hexdigest(),
        "arms": {},
    }
    for label, predictions in {"archive": archive, **arms}.items():
        files = {}
        for part, answers in (("train", train), ("test", test)):
            sub = predictions.loc[answers.index]
            path = OUT / f"{label}-{part}.csv"
            sub.to_csv(path)
            assert all(days.at[int(p)] <= answers.at[k, "asked_at"] for k, ev in sub.evidence.items() for p in ev.split())
            rows = submission.read_csv(path, ["qid", "answer", "evidence"], exact=True)
            assert not submission.validate_rows(rows, submission.read_csv(data / f"{part}.csv", ["qid", "answer_format"]), set(posts.index))
            if part == "test":
                assert sub.index.equals(read(data / "sample_submission.csv").index)
            files[part] = dict(sha256=sha256(path.read_bytes()).hexdigest(),
                               changed=int(sub.ne(archive.loc[answers.index]).any(axis=1).sum()))
        metrics = {
            k: score.score_item(item, dict(answer=predictions.at[k, "answer"], evidence=predictions.at[k, "evidence"].split()))
            for k, item in gold.items()
        }
        if label == "archive":
            baseline = metrics
        scope = [metrics[k] for k in candidates if k in gold]
        report["arms"][label] = dict(score=score.total(list(metrics.values())),
                                     scope_score=score.total(scope),
                                     paired_group_ci=grouped_ci(baseline, metrics, groups),
                                     files=files)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    run()

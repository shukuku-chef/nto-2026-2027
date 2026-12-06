"""Read explicit changes to an announced schedule."""

from collections import Counter
from datetime import date, timedelta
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
OUT = Path("/kaggle/working/status-schedule-recent")
WORD = re.compile(r"[а-яa-z]{3,}")
SENTENCE = re.compile(r"(?<=[.!?…])\s+|\n+")
STOP = set(
    "каков какой статус сейчас уже еще обещали собирались планировали что этот эта "
    "тот она они того куда когда пока нынешним этой теперь которые которую "
    "только просто разве вообще после конца все себя тогда перед".split()
)
HISTORICAL = re.compile(r"по\s+состоянию\s+на|каков\w*\s+был\w*\s+на|на\s+момент")
UNCERTAIN = re.compile(r"\b(?:если|может|могут|намерен\w*|обсужда\w*|предлож\w*|якобы|не)\s+(?:\w+\s+){0,3}$")
DELAY = re.compile(r"\b(?:перенес\w*|перенос\w*|отлож\w*|откладыва\w*|сдвин\w*|скорректир\w*)\b")
CANCEL = re.compile(
    r"\b(?:отменил\w*|отменен\w*|отменили|не\s+(?:состоится|состоятся|пройдет|пройдут)|"
    r"отказал\w*\s+от\s+(?:иде\w*|план\w*|проведе\w*|решени\w*))\b"
)
REINSTATED = re.compile(r"\b(?:все\s+(?:же|таки)|все-таки|решили\s+все-таки)\s+[^.!?\n]{0,80}"
                       r"(?:пройдет|пройдут|состоит\w*|провести|откро\w*)\b")
LATE = re.compile(r"\b(?:позже|отлож\w*\s+до|пока\s+не\s+назван\w*|"
                  r"на\s+неопределенн\w*\s+срок|нов\w*\s+(?:дат\w*|срок\w*))\b")
WHEN = (
    r"(?:\d{1,2}(?:[-–—]\d{1,2})?\s*)?"
    r"(?:январ\w*|феврал\w*|март\w*|апрел\w*|ма[йяе]|июн\w*|июл\w*|август\w*|"
    r"сентябр\w*|октябр\w*|ноябр\w*|декабр\w*|"
    r"(?:конец|начало|первую\s+половину)\s+(?:этого\s+|следующего\s+)?год\w*|"
    r"следующ\w*\s+(?:недел\w*|год\w*|месяц\w*)|20\d{2}|"
    r"(?:[ivx]+|\d|перв\w*|втор\w*|трет\w*|четверт\w*)\s+квартал\w*|"
    r"весн\w*|лето|осен\w*|зиму)"
)
NEW_DATE = re.compile(rf"\b(?:на|до|к)\s+{WHEN}\b")
PRIOR_TIME = re.compile(r"\b(?:с\s+\d{1,2}|ранее|первоначальн\w*|сначал\w*|прежде|вновь|снова)\b")
CURRENT_COMPLETION = re.compile(
    r"\b(?:полностью\s+(?:готов\w*|заверш\w*)|уже\s+открыл(?:ся|ась|ось|ись)|"
    r"состоял(?:ся|ась|ось|ись)|введен\w*\s+в\s+эксплуатацию|торжественно\s+открыли)\b"
)
TRANSITIONS = {"promised": ("postponed", "cancelled"), "done": ("promised",)}
STEM = RussianStemmer().stem


def normalize(text):
    return text.lower().replace("ё", "е")


def topic(text):
    return {STEM(word) for word in WORD.findall(text) if word not in STOP}


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def ranking(folder, checksum):
    file = next(p for p in INPUT.rglob("ranks.json") if p.parent.name == folder)
    raw = file.read_bytes()
    assert sha256(raw).hexdigest() == json.loads(file.with_name("metrics.json").read_bytes())[checksum]
    return json.loads(raw)


def statements(text, preceding=False):
    lines = [p for p in SENTENCE.split(text) if p.strip()]
    for i, line in enumerate(lines):
        following = lines[i + 1] if i + 1 < len(lines) else ""
        previous = lines[i - 1][-155:] if preceding and i else ""
        for state, cue in (("postponed", DELAY), ("cancelled", CANCEL), ("promised", REINSTATED)):
            for match in cue.finditer(line):
                lead = line[max(0, match.start() - 52):match.start()]
                if UNCERTAIN.search(lead):
                    continue
                context = line[max(0, match.start() - 140):match.end() + 180]
                near = " ".join((previous, context, following[:165]))
                revised = state != "postponed" or bool(
                    NEW_DATE.search(context)
                    or LATE.search(context)
                    or (PRIOR_TIME.search(context) and NEW_DATE.search(following[:165]))
                    or re.search(r"срок\w*[^.!?]{0,50}(?:перенес\w*|сдвин\w*)", context)
                )
                yield state, context, near, revised
        if CURRENT_COMPLETION.search(line):
            yield "done", line[:410], line[:410], True


def options(ordered, sources, weights, strict):
    best = {}
    denominator = sum(weights.values())
    for rank, pid in enumerate(ordered, 1):
        day, events = sources[pid]
        for state, line, near, typed in events:
            if strict and not typed:
                continue
            direct = topic(line) & weights.keys()
            broader = topic(near) & weights.keys()
            if len(direct) < 1 or len(broader) < 2:
                continue
            strength = (sum(weights[w] for w in sorted(direct))
                        + 0.52 * sum(weights[w] for w in sorted(broader - direct))) / denominator
            if strength < 0.17:
                continue
            item = (round(strength + 0.085 / sqrt(rank), 8), day, pid)
            old = best.setdefault(state, {})
            old[pid] = max(item, old.get(pid, item))
    return {state: sorted(hits.values(), reverse=True) for state, hits in best.items()}


def fresh_hits(found, min_day):
    eligible = [hit for hit in found if hit[1] >= min_day]
    if not eligible:
        return []
    peak = eligible[0][0]
    return sorted((hit for hit in eligible if hit[0] >= 0.8 * peak),
                  key=lambda hit: (hit[1], hit[0]), reverse=True)


def propose(found, incumbent, min_day=None):
    if min_day:
        found = {state: fresh_hits(items, min_day) for state, items in found.items()}
    possible = [(hits[0], state) for state, hits in found.items()
                if state in TRANSITIONS[incumbent] and hits]
    if not possible:
        return None
    item, state = max(possible)
    strength, day, _ = item
    conflict = [x for label, hits in found.items() if label != state for x in hits
                if x[1] > day and x[0] >= 0.96 * strength]
    return None if conflict else (state, *item)


def paired(old, new, groups):
    frame = pd.DataFrame(
        [(groups.at[k], row["w"], row["w"] * (new[k]["s"] - row["s"]))
         for k, row in old.items()], columns=["group", "weight", "gain"],
    ).groupby("group").sum().to_numpy()
    resamples = np.random.default_rng(42).integers(len(frame), size=(4000, len(frame)))
    weights, gains = frame[resamples].sum(axis=1).T
    return np.quantile(100 * gains / weights, [0.025, 0.975]).tolist()


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    story = next(INPUT.rglob("independent-story-ranks.json")).parent
    sys.path.insert(0, str(data))
    import score
    import submission

    adapted = ranking("contrastive-retrieval", "sha256")
    background = ranking("local-window-retrieval", "ranks_sha256")
    archive = pd.concat([read(story / f"pool-followup{suffix}.csv") for suffix in ("-oof", "")])
    train, test = [read(data / f"{part}.csv") for part in ("train", "test")]
    groups = read(data / "train_groups.csv")["group"]
    questions = pd.concat([train, test]).drop(columns=["answer", "evidence", "level"])
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"]).set_index("post_id")
    days = posts.date.astype(str).str[:10]
    fields = ("cue-only", "explicit-update", "two-view", "two-source", "recent-context")
    arms = {name: archive.copy() for name in fields}
    candidates = {}
    for row in questions.itertuples():
        k = row.Index
        original = archive.at[k, "answer"]
        query = topic(normalize(row.question))
        if (row.answer_format != "status" or original not in TRANSITIONS or len(query) < 2
                or HISTORICAL.search(normalize(row.question))):
            continue
        prior = list(map(int, archive.at[k, "evidence"].split()))
        views = {
            "adapted": list(dict.fromkeys([*prior, *map(int, adapted[k]["adapted"])]))[:24],
            "background": list(dict.fromkeys([*prior, *map(int, background[k]["background"])]))[:24],
        }
        ids = set().union(*views.values())
        assert all(days.at[pid] <= row.asked_at for pid in ids)
        text = {pid: normalize(posts.at[pid, "text"]) for pid in ids}
        frequency = Counter(word for article in text.values() for word in topic(article) & query)
        weights = {word: 1 + log((len(ids) + 1) / (frequency[word] + 1)) for word in sorted(query)}
        sources = {pid: (days.at[pid], list(statements(article))) for pid, article in text.items()}
        plain = {view: options(ordered, sources, weights, False) for view, ordered in views.items()}
        strict = {view: options(ordered, sources, weights, True) for view, ordered in views.items()}
        records = {}
        for label, predictions in (("cue-only", plain), ("explicit-update", strict)):
            proposals = [propose(found, original) for found in predictions.values()]
            records[label] = proposals
            available = [item for item in proposals if item]
            if not available:
                continue
            state, _, _, pid = max(available, key=lambda x: (x[1], x[2], x[3]))
            arms[label].loc[k] = state, " ".join(map(str, list(dict.fromkeys([pid, *prior]))[:5]))
        a, b = records["explicit-update"]
        if a and b and a[0] == b[0] and min(a[1], b[1]) >= 0.31 and a[2] == b[2]:
            state = a[0]
            accepted = list(dict.fromkeys([a[3], b[3]]))
            second = {pid for found in strict.values() for strength, day, pid in found[state]
                      if day == a[2] and strength >= 0.90 * min(a[1], b[1])}
            for label, proofs in (("two-view", accepted), ("two-source", accepted + sorted(second - set(accepted)))):
                if label == "two-source" and len(proofs) < 2:
                    continue
                links = list(dict.fromkeys([*proofs, *prior]))[:5]
                arms[label].loc[k] = state, " ".join(map(str, links))
                records[label] = [state, links]
        recent_sources = {pid: (days.at[pid], list(statements(article, preceding=True)))
                          for pid, article in text.items()}
        min_day = (date.fromisoformat(row.asked_at) - timedelta(days=45)).isoformat()
        recent = [propose(options(ordered, recent_sources, weights, True), original, min_day)
                  for ordered in views.values()]
        records["recent-context"] = recent
        a, b = recent
        if a and b and a[0] == b[0] and a[2] == b[2] and min(a[1], b[1]) >= 0.23:
            sources_first = list(dict.fromkeys([a[3], b[3], *prior]))[:5]
            arms["recent-context"].loc[k] = a[0], " ".join(map(str, sources_first))
        candidates[k] = records

    raw = json.dumps(candidates, sort_keys=True).encode()
    (OUT / "candidates.json").write_bytes(raw)
    gold = {item["id"]: item for item in score.load_gold([str(data / "train.csv")])}
    report = {"scope": {"train": sum(k in train.index for k in candidates),
                        "test": sum(k in test.index for k in candidates)},
              "candidates_sha256": sha256(raw).hexdigest(), "arms": {}}
    for label, predictions in {"archive": archive, **arms}.items():
        files = {}
        for part, original in (("train", train), ("test", test)):
            sub = predictions.loc[original.index]
            path = OUT / f"{label}-{part}.csv"
            sub.to_csv(path)
            rows = submission.read_csv(path, ["qid", "answer", "evidence"], exact=True)
            assert not submission.validate_rows(rows, submission.read_csv(data / f"{part}.csv", ["qid", "answer_format"]), set(posts.index))
            assert all(days.at[int(pid)] <= original.at[k, "asked_at"] for k, ev in sub.evidence.items() for pid in ev.split())
            if part == "test":
                assert sub.index.equals(read(data / "sample_submission.csv").index)
            files[part] = dict(changed=int(sub.ne(archive.loc[original.index]).any(axis=1).sum()),
                               sha256=sha256(path.read_bytes()).hexdigest())
        rows = {k: score.score_item(item, dict(answer=predictions.at[k, "answer"], evidence=predictions.at[k, "evidence"].split()))
                for k, item in gold.items()}
        if label == "archive":
            baseline = rows
        report["arms"][label] = dict(score=score.total(list(rows.values())),
                                     scope_score=score.total([rows[k] for k in candidates if k in rows]),
                                     paired_group_ci=paired(baseline, rows, groups), files=files)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    run()

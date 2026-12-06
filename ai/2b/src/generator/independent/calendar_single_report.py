"""Read a month span, a new duration, or an age limit stated in one article."""

from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import pandas as pd

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/calendar-single-report-duration")
MONTHS = "январ феврал март апрел ма июн июл август сентябр октябр ноябр декабр".split()
MONTH = r"(?:январ\w*|феврал\w*|март\w*|апрел\w*|ма[йяе]|июн\w*|июл\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*)"
SPAN = re.compile(rf"\bс\s+({MONTH})\s+(20\d\d)(?:\s*года?)?\s+(?:до|по)\s+({MONTH})\s+(20\d\d)\b")
MONTH_NUMBER = {
    "одного": 1, "двух": 2, "трех": 3, "четырех": 4, "пяти": 5, "шести": 6,
    "семи": 7, "восьми": 8, "девяти": 9, "десяти": 10, "одиннадцати": 11,
    "двенадцати": 12, "девять": 9, "десять": 10, "семь": 7, "восемь": 8,
}
NUM = r"(?:\d{1,2}|" + "|".join(MONTH_NUMBER) + ")"
CHANGE = re.compile(rf"\bс\s+({NUM})(?:[-–][а-я]+)?\s+до\s+({NUM})(?:[-–][а-я]+)?\s+месяц\w*\b")
AGE = re.compile(rf"\bдо\s+({NUM})(?:[-–][а-я]+)?\s+месяц\w*\b")
OLD = re.compile(rf"\bпрежде\b[^.!?]{{0,42}}?({NUM})\s+месяц\w*\b")
CHANGED = re.compile(r"сократ\w*|уменьш\w*|увелич\w*|срок\w*|длительност\w*")
WORD = re.compile(r"[а-я]{4,}")
SENTENCE = re.compile(r"(?<=[.!?…])\s+|\n+")
STOP = set("сколь месяц стали стало прежд разни какой возра начал оконч того после деть котор здесь вмест самый ответ питат".split())
YEAR = re.compile(r"\b20\d{2}\b")


def normalize(text):
    return text.lower().replace("ё", "е")


def topic(text):
    stemmed = {token[:5] for token in WORD.findall(text)} - STOP
    return {"мама" if token.startswith(("матер", "мам")) else token for token in stemmed}


def month(token):
    return next(i for i, prefix in enumerate(MONTHS, 1) if token.startswith(prefix))


def number(token):
    return int(token) if token.isdigit() else MONTH_NUMBER[token]


def mode(question):
    if re.search(r"разниц\w*\s+между\s+месяц", question) and "начал" in question and "окончан" in question:
        return "calendar_months"
    if re.search(r"стало\s+уходить|теперь\s+(?:занимает|уходит|требуется)", question) and OLD.search(question):
        return "new_duration"
    if re.search(r"до\s+какого\s+возраст\w*\s+в\s+месяц", question):
        return "age_limit"
    return None


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def values(line, question, kind):
    if kind == "calendar_months":
        for hit in SPAN.finditer(line):
            elapsed = (int(hit[4]) - int(hit[2])) * 12 + month(hit[3]) - month(hit[1])
            if elapsed > 0:
                yield elapsed
    elif kind == "new_duration" and CHANGED.search(line):
        start = number(OLD.search(question)[1])
        for hit in CHANGE.finditer(line):
            if number(hit[1]) == start:
                yield number(hit[2])
    elif kind == "age_limit":
        for hit in AGE.finditer(line):
            yield number(hit[1])


def choose(question, ids, posts, kind):
    terms = topic(question)
    options = []
    for rank, pid in enumerate(ids, 1):
        paragraphs = [line for line in SENTENCE.split(normalize(posts.at[pid, "text"])) if line.strip()]
        for i, line in enumerate(paragraphs):
            found = set(values(line, question, kind))
            if not found:
                continue
            overlap = terms & topic(line)
            wider = terms & topic(" ".join(paragraphs[max(0, i-2):i+2]))
            years_match = kind == "new_duration" and bool(set(YEAR.findall(question)) & set(YEAR.findall(" ".join(paragraphs))))
            if not (overlap and len(wider) >= 2 or years_match and wider):
                continue
            if kind == "age_limit" and len(overlap) < 2:
                continue
            strength = len(overlap) + .5 * len(wider - overlap) + .4 / rank
            options.extend((strength, value, pid) for value in sorted(found))
    return sorted(options, reverse=True)


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    story = next(INPUT.rglob("independent-story-ranks.json")).parent
    sys.path.insert(0, str(data))
    import score
    import submission

    path = next(p for p in INPUT.rglob("ranks.json") if p.parent.name == "contrastive-retrieval")
    dense = json.loads(path.read_bytes())
    path = next(p for p in INPUT.rglob("ranks.json") if p.parent.name == "local-window-retrieval")
    background = json.loads(path.read_bytes())
    train, test = [read(data / f"{part}.csv") for part in ("train", "test")]
    q = pd.concat([train, test]).drop(columns=["answer", "evidence", "level"])
    archive = pd.concat([read(story / f"pool-followup{suffix}.csv") for suffix in ("-oof", "")])
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"]).set_index("post_id")
    dates = posts.date.astype(str).str[:10]
    final = archive.copy()
    records = {}
    for row in q.itertuples():
        k = row.Index
        text = normalize(row.question)
        kind = mode(text) if row.answer_format == "number" and "месяц" in row.unit else None
        if not kind:
            continue
        prior = list(map(int, archive.at[k, "evidence"].split()))
        sides = [list(dict.fromkeys([*prior, *bank[k][field]]))[:24]
                 for bank, field in ((dense, "adapted"), (background, "background"))]
        assert all(dates.at[p] <= row.asked_at for ids in sides for p in ids)
        entries = [choose(text, ids, posts, kind) for ids in sides]
        records[k] = dict(kind=kind, choices=[hits[:5] for hits in entries])
        a, b = [hits[0] if hits else None for hits in entries]
        if a and b and a[1] == b[1]:
            refs = list(dict.fromkeys([a[2], b[2], *prior]))[:5]
            final.loc[k] = str(a[1]), " ".join(map(str, refs))
    report = {"scope": {part: sum(k in sub.index for k in records) for part, sub in (("train", train), ("test", test))}}
    path = OUT / "candidates.json"
    path.write_text(json.dumps(records, sort_keys=True))
    report["candidates_sha256"] = sha256(path.read_bytes()).hexdigest()
    report["files"] = {}
    for label, frame in (("archive", archive), ("selected", final)):
        for part, sub in (("train", train), ("test", test)):
            path = OUT / f"{label}-{part}.csv"
            pred = frame.loc[sub.index]
            pred.to_csv(path)
            parsed = submission.read_csv(path, ["qid", "answer", "evidence"], exact=True)
            assert not submission.validate_rows(parsed, submission.read_csv(data / f"{part}.csv", ["qid", "answer_format"]), set(posts.index))
            assert all(dates.at[int(pid)] <= sub.at[k, "asked_at"] for k, refs in pred.evidence.items() for pid in refs.split())
            report["files"][path.name] = sha256(path.read_bytes()).hexdigest()
        report[label] = score.run(str(OUT / f"{label}-train.csv"), gold=[str(data / "train.csv")])[1]["S"]
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    run()

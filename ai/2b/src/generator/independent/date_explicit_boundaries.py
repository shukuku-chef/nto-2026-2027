"""Use explicitly revised dates and reported boundaries in calendar answers."""

from calendar import monthrange
from collections import defaultdict
import csv
from datetime import date, timedelta
import json
import re

import pyarrow.parquet as pq

from check_first_report import DATA, HERE, digest, read
from replay_against_latest import run as replay
from word_date_mentions import MONTH_GENITIVE, MONTH_PATTERN

BASE = HERE / "choice-reported-amounts/latest"
OUT = HERE / "date-explicit-boundaries"
RANKS = (
    (HERE / "local-window-retrieval/local-window-retrieval/ranks.json", "whole"),
    (HERE / "contrastive-background/contrastive-background/ranks.json", "selected"),
)
REVISED = re.compile(
    rf"\bне\s+с\s+(\d{{1,2}})\s+по\s+(\d{{1,2}})\s+({MONTH_PATTERN}),\s*"
    rf"(?:как\s+[^.!?\n]{{0,45}}?,\s*)?а\s+с\s+(\d{{1,2}})\s+по\s+(\d{{1,2}})(?:-е)?"
    rf"(?:\s+({MONTH_PATTERN}))?\b"
)
CLOSING = re.compile(r"закры\w*|приостанов\w*|не будет работать")
ROPE = re.compile(r"канатн\w*\s+дорог\w*|канатк\w*|воздушн\w*\s+переправ\w*")
HEAT_START = re.compile(
    r"(?:стартовал\w*|стартует|начался)\s+отопительный сезон|отопительный сезон\s+стартовал\w*|"
    r"начал\w*\s+(?:включать отоплен\w*|подавать тепло)|тепло\s+в\s+городе\s+начали подавать"
)
APARTMENTS = re.compile(r"тепло\s+уже\s+поступило[^.]{0,380}\d+%\s+многоквартирных домов")
HEAT_YESTERDAY = re.compile(r"подача\s+тепла\s+началась\s+вчера")
SEASONS = {"весны": (3, 5), "лета": (6, 8), "осени": (9, 11), "зимы": (12, 2)}
SEASON = re.compile(r"\b(первый|последний)\s+день\s+(весны|лета|осени|зимы)\b")
BIRTH = re.compile(r"родил(?:ись|ась|ся)|рождени\w*")
THREE = re.compile(r"\b(?:тро[еяй]\w*|три|трех)\b")


def normalize(text):
    return text.lower().replace("ё", "е")


def kind(question):
    text = normalize(question)
    if "впервые" in text:
        return None
    if re.match(r"с какого (?:числа|дня)", text) and ROPE.search(text) and "закро" in text:
        return "revised"
    if "начали" in text and "нижн" in text and ("радиатор" in text or "отоплен" in text):
        return "heat"
    if BIRTH.search(text) and THREE.search(text):
        return "birth"
    return None


def revised(text, published, previous):
    for hit in REVISED.finditer(text):
        context = text[max(0, hit.start() - 150):hit.start()]
        if not ROPE.search(context) or not CLOSING.search(context):
            continue
        month = MONTH_GENITIVE[hit[3]]
        if hit[6] and MONTH_GENITIVE[hit[6]] != month:
            continue
        year = published.year + (month < published.month)
        try:
            old_start, old_end, new_start, new_end = (
                date(year, month, int(hit[n])) for n in (1, 2, 4, 5)
            )
        except ValueError:
            continue
        if published <= new_start <= new_end == old_end and previous in (old_start.isoformat(), old_end.isoformat()):
            yield new_start


def birth(text, question, published):
    title = text[:text.find("\n")] if "\n" in text else text[:205]
    descriptors = {word[:5] for word in re.findall(r"\b[а-я]{7,}\b", question)
                   if word.startswith(("бород", "полос", "пятнис", "длинно", "больш"))}
    if not descriptors or not any(stem in title for stem in descriptors):
        return
    if not BIRTH.search(title) or not THREE.search(title):
        return
    for hit in SEASON.finditer(text[:450]):
        first = hit[1] == "первый"
        month = SEASONS[hit[2]][0 if first else 1]
        year = published.year - (month > published.month)
        day = date(year, month, 1 if first else monthrange(year, month)[1])
        if 0 <= (published - day).days <= 14:
            yield day


def select(view, mode):
    valid = [day for day, docs in view.items()
             if (mode == "birth" or len(docs) >= 2)
             and (mode != "heat" or any(strong for _, strong in docs))]
    if mode == "heat":
        return min(valid, default=None)
    if len(valid) == 1:
        return valid[0]
    return None


def run():
    ranks = [(json.loads(path.read_bytes()), mode) for path, mode in RANKS]
    questions = [read(DATA / f"{part}.csv") for part in ("train", "test")]
    sources = [BASE / f"{part}.csv" for part in ("train", "test")]
    frames = [read(path) for path in sources]
    specs = {qid: (mode, row, frame[qid]["answer"]) for part, frame in zip(questions, frames)
             for qid, row in part.items() if row["answer_format"] == "date" and (mode := kind(row["question"]))}
    ids = {int(pid) for qid in specs for rank, field in ranks for pid in rank[qid][field][:32]}
    docs = {row["post_id"]: (date.fromisoformat(str(row["date"])), normalize(row["text"]))
            for row in pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date", "text"],
                                     filters=[("post_id", "in", sorted(ids))]).to_pylist()}
    offers = {}
    for qid, (mode, row, previous) in specs.items():
        views = []
        asked = date.fromisoformat(row["asked_at"])
        for rank, field in ranks:
            supported = defaultdict(list)
            for pid in rank[qid][field][:32]:
                published, text = docs[pid]
                if published > asked:
                    continue
                if mode == "revised":
                    days = revised(text, published, previous)
                elif mode == "birth":
                    days = birth(text, normalize(row["question"]), published)
                elif "нижн" not in text[:230]:
                    days = []
                elif "сегодня" in text[:230] and HEAT_START.search(text[:230]):
                    days = [published]
                elif HEAT_YESTERDAY.search(text[:420]):
                    days = [published - timedelta(days=1)]
                else:
                    days = []
                for day in set(days):
                    supported[day].append((pid, mode == "heat" and bool(APARTMENTS.search(text))))
            views.append(supported)
        decisions = [select(view, mode) for view in views]
        if decisions[0] is None or decisions[0] != decisions[1]:
            continue
        day = decisions[0]
        evidence = sorted([item for view in views for item in view[day]], key=lambda item: not item[1])
        offers[qid] = dict(mode=mode, answer=day.isoformat(), evidence=list(dict.fromkeys(pid for pid, _ in evidence))[:5])
    OUT.mkdir(exist_ok=True)
    audit = dict(ranks={str(path.relative_to(HERE)): digest(path) for path, _ in RANKS},
                 matched={p: sum(qid in specs for qid in part) for p, part in zip(("train", "test"), questions)},
                 offers=offers)
    (OUT / "offers.json").write_text(json.dumps(audit, indent=2) + "\n")
    proposals = []
    for part, frame in zip(("train", "test"), frames):
        for qid, offer in offers.items():
            if qid in frame and frame[qid]["answer"] != offer["answer"]:
                frame[qid].update(answer=offer["answer"], evidence=" ".join(map(str, offer["evidence"])))
        path = OUT / f"source-{part}.csv"
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, ["qid", "answer", "evidence"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(frame.values())
        proposals.append(path)
    replay(sources, sources, proposals, OUT / "latest")


if __name__ == "__main__":
    run()

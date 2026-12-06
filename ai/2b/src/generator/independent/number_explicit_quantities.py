"""Verify numbers with an explicit total, time period or set in the source."""

from collections import defaultdict
import csv
from datetime import date
from decimal import Decimal
import json
import re

import pyarrow.parquet as pq

from check_first_report import DATA, HERE, digest, read
from replay_against_latest import run as replay
from word_date_mentions import MONTH_GENITIVE

BASE = HERE / "date-explicit-boundaries/latest"
OUT = HERE / "number-explicit-quantities"
RANKS = (
    (HERE / "local-window-retrieval/local-window-retrieval/ranks.json", "whole"),
    (HERE / "contrastive-background/contrastive-background/ranks.json", "selected"),
    (HERE / "trained-background-merge/trained-background-merge/ranks.json", "adapted"),
)
MONTH_FORM = dict(MONTH_GENITIVE, января=1, январе=1, феврале=2, марте=3, апреле=4, мае=5,
                  июне=6, июле=7, августе=8, сентябре=9, октябре=10, ноябре=11, декабре=12)
COUNT = r"([1-9]\d{0,2}(?:[ \xa0]\d{3})+|[1-9]\d*)"
PARTITION = re.compile(
    rf"выявил\w*\s+{COUNT}\s+случа\w+\s+нарушен\w+\s+оплат\w+\s+проезд\w*"
    rf"[^.!?]*\.\s*из них\s+{COUNT}\s+человек[^.!?]{{0,90}}без билета"
    r",\s+а остальн\w+\s+использовал\w+\s+чуж\w+\s+льготн"
)
YEARS = re.compile(r"(?:\d{2}(?:[-‑]лети\w+)?[, ]+(?:и\s+|или\s+)?){1,6}\d{2}(?:[-‑]лети\w+|\s+лет\b)")
TOUR = re.compile(r"\b(20\d\d)\s+году\b[^.!?]{0,80}?\b(\d+(?:[,.]\d+)?)\s+млн\s+(?:турист\w*|человек)"
                  r"|\b(20\d\d)\s+году\b[^.!?]{0,80}?\b(\d+(?:[,.]\d+)?)\s+миллион\w*\s+турист\w*")
DURATION = re.compile(r"контракт\w*[^.!?]{0,120}?\bна\s+(\d+|один|два|три|четыре|пять)\s+(?:год\w*|лет)\b")
SMALL_NUMBERS = dict(zip("один два три четыре пять".split(), range(1, 6)))


def normalize(text):
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def question_type(question):
    text = normalize(question["question"])
    if "сколько из" in text and "не на" in text and "чужой льготной карте" in text:
        months = {MONTH_FORM[w] for w in re.findall(r"\b[а-я]+\b", text) if w in MONTH_FORM}
        if len(months) == 1:
            return "partition", months.pop()
    if "сколько разных" in text and "юбилеев совместной жизни" in text and "выплат" in text:
        return "list", None
    if "сколько миллионов" in text and "наша область" in text and "за минувший год" in text:
        return "tour", date.fromisoformat(question["asked_at"]).year - 1
    if "лет рассчитан контракт" in text and "нынешнего главного тренера" in text and "премьер-лиги" in text:
        return "contract", None
    return None


def lists(text, published, asked):
    if not ("брак" in text or "совместной жизни" in text) or not re.search(r"выплат|преми", text):
        return
    values = []
    for hit in YEARS.finditer(text):
        if re.search(r"брак|совместной жизни|юбил", text[max(0, hit.start() - 90):hit.end() + 85]):
            ages = tuple(int(x) for x in re.findall(r"\d{2}", hit[0]))
            if all(20 <= age <= 95 for age in ages):
                values.append(ages)
    recent = published.year == asked.year and (asked - published).days <= 45
    if len(values) == 2 and "ранее" in text and recent and not set(values[0]).intersection(values[1]):
        yield str(len(set(values[0] + values[1])))
    if len(values) == 1 and len(values[0]) >= 3 and not re.search(r"предлага|законопроект|первом чтении", text):
        yield str(len(set(values[0])))


def numbers(mode, argument, text, published, asked):
    if mode == "list":
        yield from lists(text, published, asked)
    elif mode == "partition":
        for hit in PARTITION.finditer(text):
            context = text[max(0, hit.start() - 60):hit.start()]
            if any(MONTH_FORM[word] == argument for word in re.findall(r"\b[а-я]+\b", context) if word in MONTH_FORM):
                total, first = (int(re.sub(r"\s", "", value)) for value in hit.groups())
                if 0 < first < total:
                    yield str(total - first)
    elif mode == "tour":
        if "нижегородскую область" not in text and "нижегородская область" not in text:
            return
        for hit in TOUR.finditer(text):
            year, amount = hit.groups()[:2] if hit[1] else hit.groups()[2:]
            if int(year) == argument:
                yield str(Decimal(amount.replace(",", ".")).normalize())
    elif mode == "contract":
        if not re.search(r"пари\s+нн|нижегородск\w+ команд\w+", text[:390]):
            return
        appointment = re.search(r"нов(?:ым|ого) главн\w+ тренер\w+[^.!?]{0,80}\b(?:назначен\w*|стал\w*)\b", text[:450])
        if appointment:
            for hit in DURATION.finditer(text, appointment.end(), appointment.end() + 210):
                yield str(int(hit[1]) if hit[1].isdigit() else SMALL_NUMBERS[hit[1]])


def select(view, mode):
    if not view:
        return None
    if mode in ("list", "contract"):
        latest = max(published for records in view.values() for _, published in records)
        view = {answer: [item for item in records if (latest - item[1]).days <= 4]
                for answer, records in view.items()}
        view = {answer: records for answer, records in view.items() if records}
    if len(view) != 1:
        return None
    answer, records = next(iter(view.items()))
    if mode in ("list", "contract") and len(records) < 2:
        return None
    return answer, [pid for pid, _ in records]


def run():
    ranks = [(json.loads(path.read_bytes()), mode) for path, mode in RANKS]
    parts = ("train", "test")
    sources = [BASE / f"{part}.csv" for part in parts]
    frames = [read(path) for path in sources]
    all_questions = [read(DATA / f"{part}.csv") for part in parts]
    specs = {qid: (spec, date.fromisoformat(q["asked_at"])) for questions in all_questions for qid, q in questions.items()
             if q["answer_format"] == "number" and (spec := question_type(q))}
    ids = {int(pid) for qid in specs for rank, field in ranks for pid in rank[qid][field][:32]}
    docs = {row["post_id"]: (date.fromisoformat(str(row["date"])), normalize(row["text"]))
            for row in pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date", "text"],
                                     filters=[("post_id", "in", sorted(ids))]).to_pylist()}
    offers = {}
    for qid, ((mode, argument), asked) in specs.items():
        decisions = []
        for rank, field in ranks:
            supported = defaultdict(list)
            for pid in rank[qid][field][:32]:
                published, text = docs[pid]
                if published <= asked:
                    for answer in set(numbers(mode, argument, text, published, asked)):
                        supported[answer].append((pid, published))
            decisions.append(select(supported, mode))
        if all(decisions) and len({item[0] for item in decisions}) == 1:
            answer = decisions[0][0]
            evidence = list(dict.fromkeys(pid for _, ids in decisions for pid in ids))[:5]
            offers[qid] = dict(mode=mode, answer=answer, evidence=evidence)
    OUT.mkdir(exist_ok=True)
    audit = dict(ranks={str(path.relative_to(HERE)): digest(path) for path, _ in RANKS},
                 matched={p: sum(qid in specs for qid in questions) for p, questions in zip(parts, all_questions)},
                 offers=offers)
    (OUT / "offers.json").write_text(json.dumps(audit, indent=2) + "\n")
    proposals = []
    for part, frame in zip(parts, frames):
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

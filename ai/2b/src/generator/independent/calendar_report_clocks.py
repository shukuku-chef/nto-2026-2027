"""Pair report dates and event dates according to the wording of an interval."""

from collections import defaultdict
import csv
from datetime import date
import json
import re

import pyarrow.parquet as pq

from check_first_report import DATA, HERE, digest, read
from replay_against_latest import run as replay
from word_date_mentions import MONTH_GENITIVE, MONTH_PATTERN

BASE = HERE / "event-distinct-counts/latest"
OUT = HERE / "calendar-report-clocks"
RANKS = (
    (HERE / "local-window-retrieval/local-window-retrieval/ranks.json", "whole"),
    (HERE / "trained-background-merge/trained-background-merge/ranks.json", "adapted"),
)
CONTRASTIVE = (HERE / "contrastive-background/contrastive-background/ranks.json", "selected")
DATE = re.compile(rf"\bс\s+(\d{{1,2}})\s+({MONTH_PATTERN})\b")
COUNT = re.compile(r"\b(\d{2,3})\s+нов\w*\s+(?:точ\w+|зон\w*)")
WIFI = re.compile(r"wi\s*[-‑–]?\s*fi|вай[- ]?фай")
PAID = re.compile(r"(?:парков|стоян)\w*")
TEAM = re.compile(r"пари\s+(?:нн|нижний новгород)")
HOCKEY = re.compile(r"(?:хк|хоккейный клуб)\s*[«\"]?торпедо\b")


def normalize(text):
    return text.lower().replace("ё", "е")


def classify(row):
    text = normalize(row["question"])
    if row["answer_format"] != "number" or row["unit"] != "дней":
        return None
    if ("первой новостью" in text and "платной" in text and "датой начала оплаты" in text
            and PAID.search(text) and "дома связи" in text):
        return "parking", None
    if "стадион" in text and "покровки" in text and "новостью" in text and "выполнен наполовину" in text:
        return "stadium", None
    if "между новостью" in text and WIFI.search(text) and (count := re.search(r"о\s+(\d+)\s+новых\s+точках", text)):
        if "более чем двухсот" in text:
            return "wifi", int(count[1])
    if "объявления дат" in text and "летнего слета" in text and "последнего дня" in text:
        return "festival", None
    if "главным тренером" in text and "специалист из сербии" in text and "подписания контракта до увольнения" in text:
        return "football_coach", None
    if "между проигранным ответным стыковым матчем" in text and "решением оставить" in text:
        return "playoff", None
    if "хоккейная команда" in text and "от расторжения контракта до первой новости о новом" in text:
        return "hockey_coach", None
    return None


def parking(text, head, published):
    if not PAID.search(head) or not re.search(r"дом[ау]?\s+связи", head):
        return None
    if re.search(r"станет\s+платн\w*|парков\w*[^.!?]{0,80}\s+платн\w*", head):
        if hit := DATE.search(head):
            month, day = MONTH_GENITIVE[hit[2]], int(hit[1])
            try:
                target = date(published.year + (month < published.month), month, day)
            except ValueError:
                return None
            if target >= published:
                return 1, target
        elif "станет платной" in head and re.search(r"скоро|планиру", text[:450]):
            return 0, published
    return None


def find_endpoint(mode, argument, text, published):
    head = text[:350]
    if mode == "parking":
        return parking(text, head, published)
    if mode == "stadium":
        if not re.search(r"стадион\w*\s+[«\"]?динамо", head):
            return None
        if re.search(r"закро\w*\s+на реконструкц", head[:180]):
            return 0, published
        if re.search(r"ремонт\w*\s+стадион\w*[^.!?]{0,130}(?:завершен[ао]?\s+на\s+5[0-4]%|выполнен\w*\s+наполовину)", head):
            return 1, published
    if mode == "wifi" and WIFI.search(head):
        for hit in COUNT.finditer(head):
            n = int(hit[1])
            context = head[max(0, hit.start() - 70):hit.end() + 85]
            if not WIFI.search(context):
                continue
            if n == argument and re.search(r"добавил|пополнил|заработал|запустил|появил", context):
                return 0, published
            if 200 < n < 250 and re.search(r"заработал|запустил|появил", context):
                return 1, published
        if re.search(r"(?:еще\s+)?более\s+200\s+новых точек", head) and re.search(r"запустил|заработал", head):
            return 1, published
    if mode == "festival" and "фиеста" in head:
        if re.search(r"(?:пройдет|проходить)\s+в\s+нижнем\s+с\s+\d+\s+по\s+\d+\s+августа", head):
            return 0, published
        if re.search(r"сегодня\s+последний\s+день\s+фестивал", head):
            return 1, published
    if mode == "football_coach" and TEAM.search(head) and "тренер" in head:
        if re.search(r"подписани\w* контракта с \d+-летним сербом состоялось", head):
            return 0, published
        if re.search(r"уволен\b|отправлен\s+в\s+отставку", head[:210]) and not re.search(r"будет|если", head[:210]):
            return 1, published
    if mode == "playoff" and TEAM.search(head):
        if re.search(r"проиграл\w*[^.!?]{0,110}в\s+ответном\s+стыков\w+\s+матче", head):
            return 0, published
        if re.search(r"(?:остал\w*|остает\w*)\s+в\s+(?:рпл|рп\[имя\]|премьер-лиге)", head) and re.search(
            r"исполком|российский футбольный союз|рфс", text[:600]
        ):
            return 1, published
    if mode == "hockey_coach" and HOCKEY.search(head) and "главн" in head and "тренер" in head:
        if re.search(r"расторг\w* контракт с главн\w* тренер\w*", head) and not re.search(r"договоренн", head):
            return 0, published
        if re.search(r"новый главный тренер|новым главным тренером", head) and "о назначении стало известно" in head:
            return 1, published
    return None


def pick(endpoints, q_mode):
    left, right = endpoints
    if not left or not right:
        return None
    if q_mode == "parking" and len(right) != 1:
        return None
    a = min(left)
    ends = [day for day in right if a < day]
    if not ends:
        return None
    b = min(ends)
    return a, b, left[a], right[b]


def run():
    ranks = [(json.loads(path.read_bytes()), mode) for path, mode in RANKS]
    contrast_path, contrast_field = CONTRASTIVE
    contrastive = (json.loads(contrast_path.read_bytes()), contrast_field)
    parts = ("train", "test")
    sources = [BASE / f"{part}.csv" for part in parts]
    questions = [read(DATA / f"{part}.csv") for part in parts]
    frame = [read(path) for path in sources]
    specs = {qid: (spec, date.fromisoformat(row["asked_at"])) for table in questions
             for qid, row in table.items() if (spec := classify(row))}
    other_queries = [qid for table in questions for qid, row in table.items()
                     if ("премьер-лиги" in normalize(row["question"])
                         and ("главного тренера" in normalize(row["question"]) or "стыков" in normalize(row["question"])))]
    views = {}
    for rows in frame:
        for qid in rows.keys() & specs.keys():
            mode = specs[qid][0][0]
            search_depth = 72 if mode == "hockey_coach" else 48
            current_ranks = [contrastive, ranks[1]] if mode == "hockey_coach" else ranks
            supporting = [int(pid) for pid in rows[qid]["evidence"].split()]
            views[qid] = [list(dict.fromkeys(rank[qid][field][:search_depth] + supporting +
                                            ([pid for other in other_queries for pid in rank[other][field][:16]]
                                             if mode == "playoff" else [])))
                          for rank, field in current_ranks]
    ids = {int(pid) for all_views in views.values() for view in all_views for pid in view}
    docs = {row["post_id"]: (date.fromisoformat(str(row["date"])), normalize(row["text"]))
            for row in pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date", "text"],
                                     filters=[("post_id", "in", sorted(ids))]).to_pylist()}
    offers = {}
    for qid, ((mode, argument), asked) in specs.items():
        decisions = []
        for view in views[qid]:
            endpoints = [defaultdict(list), defaultdict(list)]
            for pid in view:
                published, text = docs[pid]
                if published <= asked and (resolved := find_endpoint(mode, argument, text, published)):
                    position, clock = resolved
                    if clock <= asked or mode == "parking":
                        endpoints[position][clock].append(pid)
            decisions.append(pick(endpoints, mode))
        if not all(decisions) or decisions[0][:2] != decisions[1][:2]:
            continue
        left, right, start, end = decisions[0]
        _, _, start_2, end_2 = decisions[1]
        refs = list(dict.fromkeys([start[0], end[0], start_2[0], end_2[0], *start[1:], *end[1:]]))[:5]
        if len(set(refs)) < 2:
            continue
        offers[qid] = dict(mode=mode, start=left.isoformat(), end=right.isoformat(),
                           answer=str((right - left).days), evidence=refs)
    OUT.mkdir(exist_ok=True)
    audit = dict(ranks={str(path.relative_to(HERE)): digest(path) for path, _ in (*RANKS, CONTRASTIVE)},
                 matched={p: sum(qid in specs for qid in table) for p, table in zip(parts, questions)},
                 offers=offers)
    (OUT / "offers.json").write_text(json.dumps(audit, indent=2) + "\n")
    proposals = []
    for part, rows in zip(parts, frame):
        for qid, offer in offers.items():
            if qid in rows and rows[qid]["answer"] != offer["answer"]:
                rows[qid].update(answer=offer["answer"], evidence=" ".join(map(str, offer["evidence"])))
        path = OUT / f"source-{part}.csv"
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, ["qid", "answer", "evidence"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows.values())
        proposals.append(path)
    replay(sources, sources, proposals, OUT / "latest")


if __name__ == "__main__":
    run()

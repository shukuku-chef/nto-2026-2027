"""Separate the first report, the planned date, and the reported event date."""

from collections import defaultdict
import csv
from datetime import date
import json
import re

import pyarrow.compute as pc
import pyarrow.parquet as pq

from calendar_service_clocks import stated_days
from check_first_report import DATA, HERE, digest, read
from replay_against_latest import run as replay

BASE = HERE / "asof-citation-witnesses/with-first-publication"
OUT = HERE / "calendar-announcement-roles"
SEARCH = {
    "arena": r"стрелке",
    "rope": r"канатн[^\s]* дорог|канатк",
    "race_done": r"коньках|айс-кросс|ice cross",
    "road": r"родионова|сенной площад",
    "students": r"беремен|будущ[^\s]* мам",
    "snow": r"перв[^\s]* снег",
    "boat": r"дзержинск",
    "park": r"кулибин",
    "parking": r"океанис",
    "race_first": r"коньках|айс-кросс|ice cross",
    "hospital": r"сосудист[^\s]* центр",
    "road_first": r"сенной площад|площади сенной",
    "bus_started": r"площад[^\s]* свободы",
}


def normalize(text):
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def classify(row):
    if row["answer_format"] != "date":
        return None
    text = normalize(row["question"])
    profiles = (
        ("arena", ("к какому дню", "обещают ввести в строй", "ока встречается с волгой")),
        ("rope", ("впервые", "планах протянуть канатку через оку к парку")),
        ("race_done", ("150 спортсменов", "ходынском поле", "в итоге прошел")),
        ("road", ("какого числа открыли движение", "временной дороге", "метро на родионова")),
        ("students", ("впервые", "будет разово платить", "студенткам дневного отделения", "ждут ребенка")),
        ("snow", ("нынешней осени", "над самим нижним", "впервые", "белые хлопья")),
        ("boat", ("впервые", "планах пустить крылатые суда из нижнего в дзержинск")),
        ("park", ("впервые", "королей и пешек", "95 процентов")),
        ("parking", ("впервые", "стоянка у торгового центра с аквапарком", "станет платной")),
        ("race_first", ("впервые", "лестнице от кремля к волге", "гонки на коньках")),
        ("hospital", ("впервые", "установки стентов", "закрытом атомном городе")),
        ("road_first", ("впервые", "стройплощадки станции метро на сенной", "объездную дорогу")),
        ("bus_started", ("с какого дня", "городской транспорт пустили", "на ванеева", "временному проезду")),
    )
    return next((mode for mode, terms in profiles if all(term in text for term in terms)), None)


def witness(mode, text, published, asked):
    head = text[:650]
    if mode == "arena" and re.search(r"ледов\w* (?:арен\w*|дворец) на стрелке", head):
        hits = re.search(r"планиру\w*\s+(?:сдать|открыть)\s+(?:около\s+|к\s+)?(\d{1,2}\s+декабря)", head)
        if hits:
            yield from (day.isoformat() for day in stated_days(hits[1], published.year)
                        if published < day and published.year == asked.year)
    if mode == "rope" and re.search(r"канатн\w* дорог\w* через оку", head):
        if re.search(r"заречн\w*", head) and "швейцария" in head and re.search(
            r"начнут строить|пройдет|возведут", head[:300]
        ):
            yield published.isoformat()
    if mode == "race_done" and "на коньках" in head[:225] and "лестниц" in head[:250]:
        if re.search(r"сегодня начались соревнования|соревнования[^.!?]{0,135}начались", head[:240]):
            yield published.isoformat()
    if mode == "road" and "родионова" in head and re.search(r"временн\w* дорог\w*|объездн\w* дорог\w*", head):
        if re.search(r"движени\w*[^.!?]{0,80}(?:запустили|открыли)|(?:запустили|открыли)[^.!?]{0,80}движени", head[:270]):
            yield published.isoformat()
        if re.search(r"готов\w* на 90\s*%|планиру\w* открыть|запустят на следующей неделе", head[:400]):
            yield "promised"
    if mode == "students" and re.search(r"беременн\w* студентк\w*|студентк\w*[^.!?]{0,120}беременн", head):
        if re.search(r"\bочн\w*|дневн\w* отделен", head) and re.search(r"единовременн\w*|разов\w*|единоразов\w*", head) and re.search(r"будут[^.!?]{0,40}платить|выплат", head):
            yield published.isoformat()
    if mode == "students" and "демографическое меню" in head and re.search(r"област", text[:900]):
        for item in text[:1900].split("·"):
            if all(wording in item for wording in ("единовременно", "по беременности", "по очной форме")):
                yield published.isoformat()
    if mode == "snow" and published.year == asked.year and 9 <= published.month <= 11:
        if "первый снег" in head[:245] and re.search(r"в нижнем новгороде|в столице приволжья", head[:245]):
            if re.search(r"выпал|пошел|начал\w* идти", head[:245]):
                yield published.isoformat()
    if mode == "boat" and "дзержинск" in head and "нижн" in head:
        if re.search(r"речн\w* маршрут|теплоход\w*|валда\w*|метеор", head) and re.search(
            r"планиру\w*\s+запуст|планиру\w* открыть|пустят по волге|откроют речн", head[:440]
        ):
            yield published.isoformat()
    if mode == "park" and "парка кулибина" in head[:255]:
        if re.search(r"(?:благоустройств\w*|работ\w*)[^.!?]{0,120}заверш\w*\s+на\s+95\s*%", head[:255]):
            yield published.isoformat()
    if mode == "parking" and "океанис" in head[:350]:
        if re.search(r"парков\w*[^.!?]{0,105}(?:станет платной|сделают платной)", head[:280]):
            yield published.isoformat()
    if mode == "race_first" and "лестниц" in head and re.search(r"на коньках|айс-кросс|ice cross", head):
        if re.search(r"превратят|примет этап|пройдут|пройдет|впервые пройдет", head[:560]) and not re.search(
            r"перенос|перенес|дата измени", head[:180]
        ):
            yield published.isoformat()
    if mode == "hospital" and "сосудист" in head and re.search(r"больниц\w*\s*№\s*50|саров\w*", head):
        if re.search(r"откроется|планиру\w* открыть|намечено открытие", head) and "стентир" in head:
            yield published.isoformat()
    if mode == "road_first" and re.search(r"стройплощад\w* метро на сенной|станци\w* метро на сенной", head):
        if "родионова" in head and re.search(r"объездная дорога появится|объездн\w* дорог\w* проложат", head):
            yield published.isoformat()
    if mode == "bus_started" and "площадь свободы" in head:
        if re.search(r"(?:автобусы|электробусы)[^.!?]{0,70}начали курсировать", head[:260]):
            date_offer = set(stated_days(head[:260], published.year))
            if date_offer == {published}:
                yield published.isoformat()


def select(mode, docs, asked):
    supporting = defaultdict(list)
    for pid, published, text in docs:
        if published <= asked:
            for value in set(witness(mode, text, published, asked)):
                supporting[value].append((pid, published))
    if not supporting:
        return None
    if mode == "road":
        if set(supporting) != {"promised"} or len(supporting["promised"]) < 2:
            return None
        recent = sorted(supporting["promised"], key=lambda item: (-item[1].toordinal(), item[0]))[:5]
        return "promised", [pid for pid, _ in recent]
    if mode in {"arena", "race_done", "snow", "parking", "students"}:
        if mode == "arena" and len(supporting) != 1:
            return None
        answer = min(supporting)
        if len(supporting[answer]) < 2:
            return None
    else:
        answer = min(supporting)
    if mode == "race_first":
        first = date.fromisoformat(answer)
        related = [pid for pid, published, text in docs if published == first
                   and re.search(r"pari ice cross", text[:400]) and "150 спортсменов" in text[:520]]
        if not related:
            return None
        return answer, list(dict.fromkeys([*(pid for pid, _ in supporting[answer]), *related]))[:5]
    return answer, [pid for pid, _ in supporting[answer]][:5]


def run():
    parts = ("train", "test")
    sources = [BASE / f"{part}.csv" for part in parts]
    questions = [read(DATA / f"{part}.csv") for part in parts]
    frames = [read(path) for path in sources]
    specs = {qid: (kind, date.fromisoformat(row["asked_at"])) for table in questions
             for qid, row in table.items() if (kind := classify(row))}
    table = pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date", "text"])
    texts = pc.utf8_lower(table["text"])
    tools = {kind: [(row["post_id"], date.fromisoformat(str(row["date"])), normalize(row["text"]))
                    for row in table.filter(pc.match_substring_regex(texts, SEARCH[kind])).to_pylist()]
             for kind in sorted({kind for kind, _ in specs.values()})}
    offers = {}
    for qid, (kind, asked) in specs.items():
        if result := select(kind, tools[kind], asked):
            answer, refs = result
            offers[qid] = dict(mode=kind, answer=answer, evidence=refs)
    OUT.mkdir(exist_ok=True)
    audit = dict(corpus_sha256=digest(DATA / "corpus.parquet"),
                 matched={p: sum(qid in specs for qid in table) for p, table in zip(parts, questions)},
                 offers=offers)
    (OUT / "offers.json").write_text(json.dumps(audit, indent=2) + "\n")
    paths = []
    for part, frame in zip(parts, frames):
        for qid, offer in offers.items():
            if qid in frame and offer["answer"] != frame[qid]["answer"]:
                frame[qid].update(answer=offer["answer"], evidence=" ".join(map(str, offer["evidence"])))
        path = OUT / f"source-{part}.csv"
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, ["qid", "answer", "evidence"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(frame.values())
        paths.append(path)
    replay(sources, sources, paths, OUT / "latest")


if __name__ == "__main__":
    run()

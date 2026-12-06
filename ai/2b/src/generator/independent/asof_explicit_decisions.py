"""Revisit unresolved answers using explicit decisions before the cutoff."""

from collections import defaultdict
import csv
from datetime import date, timedelta
from decimal import Decimal
import json
import re

import pyarrow.compute as pc
import pyarrow.parquet as pq

from check_first_report import DATA, HERE, digest, read
from replay_against_latest import run as replay
from word_date_mentions import MONTH_GENITIVE, MONTH_PATTERN

BASE = HERE / "calendar-service-clocks/latest"
OUT = HERE / "asof-explicit-decisions"
DAY = re.compile(rf"\b(\d{{1,2}})\s+({MONTH_PATTERN})\b")
ROUTES = re.compile(r"№\s*(\d+)")
FINISHED = re.compile(r"трамва\w*[^.!?]{0,135}официально\s+вышли|движение\s+трамва\w*[^.!?]{0,175}возобновлено")
PLANNED = re.compile(r"снова\s+начнут\s+ходить\s+с|возобновляется\s+с")
LANDFILL = re.compile(r"полигон\w*\s+тбо|мусорн\w*\s+полигон\w*|свалк\w*")
FIRE = re.compile(r"горит\w*|пожар\w*|загорел\w*|возгоран\w*")
PUT_OUT = re.compile(r"пожар[^.!?]{0,90}полностью\s+ликвидирован|пожар[^.!?]{0,90}ликвидирован\w*\s+в\s+полном\s+об")
CANCEL = re.compile(r"отмен[еи]\w*|не\s+состоится|не\s+проводить")
DELAY = re.compile(r"срок\w*[^.!?]{0,100}перенес\w*|открыти\w*[^.!?]{0,100}перенес\w*")
TARGET = re.compile(r"\b(?:на|в)\s+(?:январ\w*|феврал\w*|март\w*|апрел\w*|ма[йяе]|июн\w*|июл\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*)\s+20\d\d")
FARE = re.compile(r"\b(\d{2,3})\s+рубл\w*\s+вместо\s+(\d{2,3})\b")
SAVING = re.compile(r"сэкономить\s+(\d{1,3})\s+рубл\w*")
THOUSANDS = r"\(\s*(\d+(?:[,.]\d+)?)\s+тыс\.?(?:\s+человек)?\)"
MOSCOW = re.compile(r"москв(?:ой|у|а)\s*" + THOUSANDS)
PETERSBURG = re.compile(r"санкт-петербург(?:ом|е)?\s*" + THOUSANDS)
CAPACITY = re.compile(r"\b(\d{2,4})\s+тыс(?:\.|яч\w*)")


def normalize(text):
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def topic(row, answer):
    if answer not in {"skip", "no_info", "promised"}:
        return None
    text = normalize(row["question"])
    fmt = row["answer_format"]
    if "кольце в заречной части" in text or "кольцо в заречной части" in text:
        if fmt == "number" and "первого сообщения о сдвиге" in text:
            return "tram_interval"
        if fmt == "yesno" and "вернулись вагоны" in text:
            return "tram_state"
    if re.search(r"пряни[чк]", text) and ("куча отходов" in text or "холм с отходами" in text):
        if fmt == "date" and "впервые написали" in text:
            return "fire_first"
        if fmt == "status" and "потушили" in text and "целиком" in text:
            return "fire_out"
    if fmt == "status" and all(phrase in text for phrase in ("гулянье", "у озера", "ножовщиков", "под павловом")):
        return "festival"
    if fmt == "status" and all(word in text for word in ("в обход", "котлован", "ванеева", "варваркой")):
        return "road"
    if fmt == "number" and all(word in text for word in ("за десять спусков", "январе", "турникет", "цен", "лиц")):
        return "fare"
    if fmt == "number" and all(word in text for word in ("январские каникулы", "уехало по рельсам", "городом на неве", "главным городом страны")):
        return "holiday_rail"
    if fmt == "number" and all(word in text for word in ("тысяч машин в год", "плановая мощность", "волг", "летом 2024")):
        return "production"
    return None


def find_date(fragment, year):
    dates = set()
    for hit in DAY.finditer(fragment):
        day, month = int(hit[1]), MONTH_GENITIVE[hit[2]]
        try:
            dates.add(date(year, month, day))
        except ValueError:
            pass
    return next(iter(dates)) if len(dates) == 1 else None


def tram(records, asked, interval):
    planned, completed, changes = defaultdict(list), defaultdict(list), defaultdict(list)
    for pid, published, text in records:
        if not asked - timedelta(days=120) <= published <= asked:
            continue
        head = text[:390]
        routes = tuple(sorted(set(ROUTES.findall(head))))
        if len(routes) >= 2 and "сормов" in head and (match := PLANNED.search(head)):
            when = find_date(head[match.end():match.end() + 24], published.year)
            if when and published <= when <= asked and (when - published).days <= 7:
                planned[(routes[:2], when)].append(pid)
        if len(routes) >= 2 and FINISHED.search(head):
            completed[(routes[:2], published)].append(pid)
        if re.search(r"сормов\w*\s+(?:район\w*|кольц\w*)", head) and "трамвайн" in head and re.search(
            r"реконструкц\w*[^.!?]{0,160}(?:продлил|продлен|перенес)", head
        ):
            changes[published].append(pid)
    possible = planned.keys() & completed.keys()
    if len(possible) != 1:
        return None
    pair = next(iter(possible))
    end = pair[1]
    evidence = [*completed[pair], *planned[pair]]
    if not interval:
        return "yes", list(dict.fromkeys(evidence))[:5]
    earlier = [day for day, refs in changes.items() if day < end and len(refs) >= 2]
    if len(earlier) != 1:
        return None
    start = earlier[0]
    refs = [changes[start][0], *evidence, *changes[start][1:]]
    return str((end - start).days), list(dict.fromkeys(refs))[:5]


def landfill(records, asked, out):
    first, confirmations = defaultdict(list), []
    for pid, published, text in records:
        if not asked - timedelta(days=38) <= published <= asked:
            continue
        head = text[:370]
        if not LANDFILL.search(head):
            continue
        if "городецк" in head or "городцом" in head or "смольк" in head:
            if FIRE.search(head) and not re.search(r"ликвидир|тушени[ея]\s+заверш", head):
                first[published].append(pid)
        if PUT_OUT.search(head):
            event_date = find_date(head[:210], published.year)
            if event_date and event_date < published:
                confirmations.append((event_date, pid))
    candidates = [day for day, pids in first.items() if len(pids) >= 2]
    if not candidates:
        return None
    start = min(candidates)
    if not out:
        if (asked - start).days <= 20:
            return start.isoformat(), first[start][:5]
        return None
    confirmed = [pid for began, pid in confirmations if began == start]
    if confirmed:
        return "done", list(dict.fromkeys([*confirmed, *first[start]]))[:5]
    return None


def latest_decision(records, asked, mode):
    valid, newer = defaultdict(list), []
    for pid, published, text in records:
        if not asked - timedelta(days=45) <= published <= asked:
            continue
        head = text[:430]
        if mode == "festival":
            if not ("тоскани" in head and "ворсм" in head and "фестивал" in head):
                continue
            if CANCEL.search(head) and re.search(r"в этом году|должно было|этот раз", head):
                valid[published].append(pid)
            elif re.search(r"состоится|пройдет", head):
                newer.append(published)
        else:
            if "площади свободы" not in head or not re.search(r"объездн|временн\w*\s+дорог", head):
                continue
            if DELAY.search(head) and TARGET.search(head):
                valid[published].append(pid)
            elif re.search(r"дорог\w*[^.!?]{0,70}открыли|движени\w*[^.!?]{0,80}запустили", head):
                newer.append(published)
    if not valid:
        return None
    latest = max(valid)
    evidence = [pid for day in sorted(valid, reverse=True) if (latest - day).days <= 3 for pid in valid[day]]
    if len(evidence) >= 2 and not any(day > latest for day in newer):
        return ("cancelled" if mode == "festival" else "postponed"), evidence[:5]
    return None


def fare(records, asked):
    support = defaultdict(list)
    exact = set()
    for pid, published, text in records:
        if not (published.year == asked.year and published.month == 1 and published <= asked):
            continue
        if "метро" not in text[:350] or not re.search(r"биометр|улыбк", text[:350]):
            continue
        if hit := FARE.search(text[:420]):
            discount = int(hit[2]) - int(hit[1])
            if discount > 0:
                support[discount].append(pid)
                exact.add(pid)
        elif hit := SAVING.search(text[:350]):
            support[int(hit[1])].append(pid)
    if len(support) == 1:
        saving, refs = next(iter(support.items()))
        if len(refs) >= 2 and exact:
            return str(10 * saving), list(dict.fromkeys([*(pid for pid in refs if pid in exact), *refs]))[:5]
    return None


def holiday_rail(records, asked):
    candidates = defaultdict(list)
    for pid, published, text in records:
        if not (date(asked.year, 1, 8) <= published <= asked):
            continue
        if not re.search(r"гжд|железн\w* дорог", text) or not re.search(r"новогодн\w+\s+праздничн|в\s+праздники", text):
            continue
        for clause in text.split("наиболее популярны")[1:]:
            m, p = MOSCOW.search(clause), PETERSBURG.search(clause)
            if m and p and re.search(r"столиц\w* приволжья|нижн", clause[:180]):
                left, right = (Decimal(hit[1].replace(",", ".")) for hit in (m, p))
                if left > right:
                    candidates[str(int((left - right) * 1000))].append(pid)
    if len(candidates) == 1:
        answer, refs = next(iter(candidates.items()))
        return answer, refs[:5]
    return None


def production(records, asked):
    old, new = defaultdict(list), defaultdict(list)
    for pid, published, text in records:
        head = text[:430]
        if not (published <= asked and re.search(r"[«\"„]волга|\bvolga\b", head) and "нижн" in head):
            continue
        phase = old if date(2024, 6, 1) <= published <= date(2024, 8, 31) else new
        if phase is new and not 0 <= (asked - published).days <= 45:
            continue
        for match in CAPACITY.finditer(head):
            nearby = head[max(0, match.start() - 70):match.end() + 85]
            if re.search(r"выпуска\w*|выпуск\b|производственн\w+\s+мощност\w*", nearby) and "в год" in nearby:
                phase[int(match[1])].append(pid)
    if len(old) == len(new) == 1:
        (before, left), (after, right) = (next(iter(phase.items())) for phase in (old, new))
        if after > before and len(set(right)) >= 2:
            return str(after - before), list(dict.fromkeys([left[0], right[0], *left[1:], *right[1:]]))[:5]
    return None


def run():
    parts = ("train", "test")
    sources = [BASE / f"{part}.csv" for part in parts]
    questions = [read(DATA / f"{part}.csv") for part in parts]
    frames = [read(path) for path in sources]
    specs = {qid: (kind, date.fromisoformat(row["asked_at"])) for table, rows in zip(questions, frames)
             for qid, row in table.items() if (kind := topic(row, rows[qid]["answer"]))}
    table = pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date", "text"])
    texts = pc.utf8_lower(table["text"])
    patterns = {
        "tram": r"сормов|трамва[^\s]*.*№\s*\d+",
        "fire": r"полигон|свалк",
        "festival": r"тоскани",
        "road": r"площади свободы",
        "fare": r"биометр|улыбк",
        "holiday_rail": r"гжд|железн[^\s]* дорог",
        "production": r"волга|volga",
    }
    records = {key: [(row["post_id"], date.fromisoformat(str(row["date"])), normalize(row["text"]))
                     for row in table.filter(pc.match_substring_regex(texts, pattern)).to_pylist()]
               for key, pattern in patterns.items()}
    offers = {}
    for qid, (kind, asked) in specs.items():
        if kind.startswith("tram"):
            result = tram(records["tram"], asked, kind == "tram_interval")
        elif kind.startswith("fire"):
            result = landfill(records["fire"], asked, kind == "fire_out")
        elif kind == "fare":
            result = fare(records[kind], asked)
        elif kind == "holiday_rail":
            result = holiday_rail(records[kind], asked)
        elif kind == "production":
            result = production(records[kind], asked)
        else:
            result = latest_decision(records[kind], asked, kind)
        if result:
            answer, refs = result
            offers[qid] = dict(mode=kind, answer=answer, evidence=refs)
    OUT.mkdir(exist_ok=True)
    audit = dict(corpus_sha256=digest(DATA / "corpus.parquet"),
                 matched={p: sum(qid in specs for qid in table) for p, table in zip(parts, questions)},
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

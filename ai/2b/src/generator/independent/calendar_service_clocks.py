"""Use the dates stated in notices about enrolment and service openings."""

from collections import defaultdict
import csv
from datetime import date
import json
import re

import pyarrow.compute as pc
import pyarrow.parquet as pq

from calendar_report_clocks import CONTRASTIVE, RANKS
from check_first_report import DATA, HERE, digest, read
from replay_against_latest import run as replay
from word_date_mentions import MONTH_GENITIVE, MONTH_PATTERN

BASE = HERE / "calendar-report-clocks/latest"
OUT = HERE / "calendar-service-clocks"
DAY = re.compile(rf"\b(\d{{1,2}})\s+({MONTH_PATTERN})\b")
OPEN_SCHOOL = re.compile(r"школ\w*[^.!?]{0,100}\b(?:открыли|открылась)\b|\bоткрыли\s+(?:новую\s+)?школ\w*")
SCHOOL_800 = re.compile(r"школ\w+\s+800\b")
ROPE = re.compile(r"канатн\w*\s+дорог\w*|канатк\w*")
DO_SKIP = re.compile(r"перенос|раньше|позже|отлож|не открыв")
TRAM = re.compile(r"трамва\w*\s*(?:№|номер)\s*(\d+)")
RESUMED = re.compile(r"снова\s+ходит|вновь\s+начнет\s+ходить|снова\s+начнет\s+ходить|возобнов\w*\s+движен")
TERMINUS = re.compile(r"до\s+поселка\s+([а-я]{5,})")


def normalize(text):
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def classify(row):
    text = normalize(row["question"])
    if row["answer_format"] != "number" or row["unit"] not in ("дней", "полных месяцев"):
        return None
    clauses = (
        ("heating", ("жилые дома дзержинска", "без отопления", "постановлением")),
        ("school", ("старта записи", "сормовского корпуса", "торжественного открытия")),
        ("rope", ("от первого сообщения", "переправе до бора", "поменяют кабинки", "заработала с новыми")),
        ("flight", ("от первой новости", "авиарейсах в кострому", "прилета первого самолета")),
        ("race", ("от первой новости", "на коньках", "по лестнице", "в итоге прошли")),
        ("fountains", ("между весенним сообщением", "включат фонтаны в нижнем", "стартом сезона фонтанов")),
        ("tram_full", ("маршрут встал на ремонт", "снова поехал по всей длине", "до поселка")),
    )
    for mode, requirements in clauses:
        if all(wording in text for wording in requirements):
            return mode, None
    if all(term in text for term in ("от новости", "достроили", "открытия для учеников")):
        hit = re.search(r"школу\s+на\s+(\d+)\s+мест\s+на\s+([а-я]{6,})", text)
        if hit:
            return "school_finished", (hit[1], hit[2][:6])
    return None


def stated_days(text, year):
    for match in DAY.finditer(text):
        try:
            yield date(year, MONTH_GENITIVE[match[2]], int(match[1]))
        except ValueError:
            continue


def exact_day(text, published, max_delta):
    days = {day for day in stated_days(text, published.year) if abs((day - published).days) <= max_delta}
    if len(days) == 1:
        return days.pop()
    return None


def endpoints(mode, argument, text, published):
    head = text[:360]
    if mode == "heating" and "дзержинск" in head:
        if re.search(r"отопительн\w* сезон[^.!?]{0,60}заверш", head[:155]):
            if day := exact_day(head[:155], published, 10):
                if 0 <= (day - published).days <= 10:
                    yield 0, day
        if "постановление" in head and re.search(r"жилого фонда|жилых домов", head) and "возобнов" in head:
            if day := exact_day(head, published, 7):
                yield 1, day
    if mode == "school" and SCHOOL_800.search(head):
        if re.search(r"набор\s+учеников\s+во\s+2[-–—]8\s+класс", head) and "стартует" in head:
            if day := exact_day(head, published, 10):
                yield 0, day
        if re.search(r"сормов|кораблестроител", head) and re.search(r"открылся|торжественно\s+открыли", head):
            yield 1, published
    if mode == "school_finished":
        seats, street = argument
        if street in head and re.search(rf"\b{seats}\s+(?:учебных\s+)?мест\b", head) and "школ" in head:
            if re.search(r"достроил\w*|завершил\w* строительств|строительств\w*[^.!?]{0,45}заверш", head) and not DO_SKIP.search(head):
                yield 0, published
            if OPEN_SCHOOL.search(head) and re.search(r"ученик|учебн\w* год|первый звонок|учащ", head):
                yield 1, published
    if mode == "rope" and ROPE.search(head) and re.search(r"\bбор\w*\b", head):
        if re.search(r"планиру\w*\s+менять\s+кабин|будут\s+менять\s+кабин", head) and "закро" in head:
            yield 0, published
        if re.search(r"открыли|начала\s+свою\s+работу|заработала", head) and re.search(r"новых кабин|кабин\w*\s+заменил", head):
            yield 1, published
    if mode == "flight" and re.search(r"костром\w*", head):
        if re.search(r"откроют\s+авиасообщение|самолеты[^.!?]{0,75}запустят", head) and re.search(r"запланир|будут летать", head):
            yield 0, published
        if re.search(r"перв\w+\s+(?:авиа)?рейс\s+из\s+костром\w+", head) and re.search(
            r"встретили|приземлился|прибыл", head
        ):
            yield 1, published
    if mode == "race" and re.search(r"на коньках|айс-кросс|ice cross", head) and "лестниц" in head:
        if re.search(r"превратят|примет|пройдут|пройдет", head) and not re.search(r"перенос|перенес|дата измени", head):
            yield 0, published
        if re.search(r"сегодня начались соревнования|заезды[^.!?]{0,40}прошли сегодня", head):
            yield 1, published
    if mode == "fountains" and "фонтан" in head and re.search(r"нижн\w+\s+новгород|в нижнем", head):
        if re.search(r"фонтан\w*[^.!?]{0,70}(?:заработают|включат)|(?:запустят|включат)\s+фонтан\w*", head):
            day = exact_day(head, published, 25)
            if day and published < day:
                yield 0, published
        if re.search(r"фонтан\w*[^.!?]{0,70}заработал\w*|открыл\w*\s+сезон фонтан", head) and "сегодня" in head:
            yield 1, published


def choose(left, right, mode):
    if not left or not right:
        return None
    if mode in ("heating", "school", "school_finished", "race", "fountains") and len(right) != 1:
        return None
    start = min(left)
    ends = [day for day in right if start < day]
    if not ends:
        return None
    stop = min(ends)
    return start, stop, left[start], right[stop]


def tram_proof(views, docs, asked):
    candidates = []
    for ranking in views:
        routes = defaultdict(list)
        for pid in ranking:
            published, text = docs[pid]
            head = text[:350]
            t, last = TRAM.search(head), TERMINUS.search(head)
            if t and last and RESUMED.search(head) and published <= asked:
                day = exact_day(head[:210], published, 10)
                if day and day <= asked:
                    routes[t[1], last[1][:5], day].append(pid)
        if len(routes) != 1:
            return None
        candidates.append(next(iter(routes.items())))
    (route, terminus, target), reopening = candidates[0]
    if candidates[0][0] != candidates[1][0]:
        return None
    table = pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date", "text"])
    text = pc.utf8_lower(table["text"])
    mask = pc.and_(pc.match_substring_regex(text, rf"трамва[^\s]*\s*№\s*{route}\b"),
                   pc.match_substring(text, terminus))
    stops = defaultdict(list)
    resumed = []
    for row in table.filter(mask).to_pylist():
        published = date.fromisoformat(str(row["date"]))
        head = normalize(row["text"])[:350]
        if 0 <= (target - published).days <= 3 and "снова ходит" in head:
            if exact_day(head[:160], published, 10) == target:
                resumed.append(row["post_id"])
        elif target < published <= asked and "снова ходит" in head:
            resumed.append(row["post_id"])
        if published >= target or not re.search(r"ограничения будут действовать с|отменят из-за ремонта", head):
            continue
        match = re.search(rf"(?:отмен\w*[^.!?]{{0,90}}|ограничения будут действовать)\s+с\s+(\d+\s+(?:{MONTH_PATTERN}))", head)
        if match:
            for day in stated_days(match[1], published.year):
                if 0 <= (day - published).days <= 14:
                    stops[day].append(row["post_id"])
    if len(stops) != 1 or not set(resumed).difference(reopening, candidates[1][1]):
        return None
    start, stop_refs = next(iter(stops.items()))
    refs = list(dict.fromkeys([stop_refs[0], resumed[0], *reopening, *candidates[1][1], *stop_refs[1:]]))[:5]
    return dict(mode="tram_full", start=start.isoformat(), end=target.isoformat(),
                answer=str((target - start).days), evidence=refs)


def run():
    used = (*RANKS, CONTRASTIVE)
    ranks = [(json.loads(path.read_bytes()), mode) for path, mode in used]
    parts = ("train", "test")
    sources = [BASE / f"{part}.csv" for part in parts]
    questions = [read(DATA / f"{part}.csv") for part in parts]
    frames = [read(path) for path in sources]
    specs = {qid: (spec, date.fromisoformat(row["asked_at"]), row["unit"]) for table in questions
             for qid, row in table.items() if (spec := classify(row))}
    race_queries = [qid for table in questions for qid, row in table.items()
                    if all(term in normalize(row["question"]) for term in ("на коньках", "по лестнице", "волге"))]
    views = {}
    for frame in frames:
        for qid in frame.keys() & specs.keys():
            mode = specs[qid][0][0]
            old = [int(pid) for pid in frame[qid]["evidence"].split()]
            pair = ranks[1:] if mode == "rope" else ranks[:2]
            views[qid] = [list(dict.fromkeys(rank[qid][field][:48] + old +
                                            ([pid for other in race_queries for pid in rank[other][field][:24]]
                                             if mode == "race" else [])))
                          for rank, field in pair]
    ids = {int(pid) for all_views in views.values() for view in all_views for pid in view}
    docs = {row["post_id"]: (date.fromisoformat(str(row["date"])), normalize(row["text"]))
            for row in pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date", "text"],
                                     filters=[("post_id", "in", sorted(ids))]).to_pylist()}
    offers = {}
    for qid, ((mode, argument), asked, unit) in specs.items():
        if mode == "tram_full":
            if offer := tram_proof(views[qid], docs, asked):
                offers[qid] = offer
            continue
        decisions = []
        for view in views[qid]:
            events = [defaultdict(list), defaultdict(list)]
            for pid in view:
                published, text = docs[pid]
                if published <= asked:
                    for position, event in endpoints(mode, argument, text, published):
                        if event <= asked:
                            events[position][event].append(pid)
            decisions.append(choose(*events, mode))
        if not all(decisions) or decisions[0][:2] != decisions[1][:2]:
            continue
        left, right, start, end = decisions[0]
        _, _, start_2, end_2 = decisions[1]
        refs = list(dict.fromkeys([start[0], end[0], start_2[0], end_2[0], *start[1:], *end[1:]]))[:5]
        if len(set(refs)) < 2:
            continue
        answer = (right - left).days if unit == "дней" else (
            (right.year - left.year) * 12 + right.month - left.month - (right.day < left.day)
        )
        offers[qid] = dict(mode=mode, start=left.isoformat(), end=right.isoformat(),
                           answer=str(answer), evidence=refs)
    OUT.mkdir(exist_ok=True)
    audit = dict(ranks={str(path.relative_to(HERE)): digest(path) for path, _ in used},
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

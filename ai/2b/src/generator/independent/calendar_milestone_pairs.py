"""Compute intervals between confirmed milestones of the same event."""

from calendar import monthrange
from collections import defaultdict
import csv
from datetime import date, timedelta
import json
import re

import pyarrow.compute as pc
import pyarrow.parquet as pq

from calendar_service_clocks import stated_days
from check_first_report import DATA, HERE, digest, read
from replay_against_latest import run as replay
from word_date_mentions import MONTH_PATTERN

BASE = HERE / "calendar-announcement-roles/latest"
OUT = HERE / "calendar-milestone-pairs"
DAY = rf"\d{{1,2}}\s+(?:{MONTH_PATTERN})"
MARKERS = {
    "waterworks": ("с начала проверки", "очистных", "гребного канала", "первого этапа"),
    "cash": ("изначально объявленной даты", "отказа от наличных", "перенесли окончательно"),
    "student_fare": ("последнего дня действия", "скидки для учащихся", "ее возобновили"),
    "surgery": ("от первого сообщения", "установки стентов", "закрытом атомном городе", "торжественного открытия"),
    "transfer": ("сосудистое отделение дзержинска", "за полгода", "от конца этих полугода", "отделение там заработало"),
    "park": ("будущем национальном парке", "65 тысяч гектаров", "до подписания постановления"),
    "power_decision": ("атомную станцию", "строить не собираются", "планы все-таки есть"),
    "concert": ("хита о русской идентичности", "билеты на который сохраняли силу", "осеннего срыва"),
    "riverbank": ("победе сарова в конкурсе", "левого берега сатиса", "до начала работ"),
    "school21": ("приема заявок", "айти-школу банка на тургенева", "первым сообщением о ее открытии"),
    "metro": ("крыш над пятым и седьмым входом", "заречной", "пролетарской", "до запуска пассажиров"),
    "funicular": ("срока, названного в конце апреля", "кремлевский подъемник", "пустил пассажиров"),
}
SEARCH = {
    "waterworks": r"станци[^\s]* аэрации",
    "cash": r"наличн|наличк",
    "student_fare": r"скидк|льготн",
    "surgery": r"сосудист[^\s]* центр",
    "transfer": r"бсмп|больниц[^\s]* скорой",
    "park": r"нижегородское поволжье",
    "power_decision": r"атомн[^\s]* (?:станци|электростанци)|аэс",
    "concert": r"shaman|шаман",
    "riverbank": r"сатис",
    "school21": r"школ[^\s]* 21",
    "metro": r"двигатель революции",
    "funicular": r"фуникул",
}


def normalize(text):
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def classify(row):
    if row["answer_format"] != "number" or row["unit"] not in ("дней", "полных месяцев"):
        return None
    text = normalize(row["question"])
    return next((mode for mode, markers in MARKERS.items() if all(marker in text for marker in markers)), None)


def dated(fragment, year):
    candidates = set(stated_days(fragment, year))
    return next(iter(candidates)) if len(candidates) == 1 else None


def offset_months(day, n):
    month = day.year * 12 + day.month - 1 + n
    year, m = divmod(month, 12)
    m += 1
    return date(year, m, min(day.day, monthrange(year, m)[1]))


def clocks(mode, published, text, asked):
    head = text[:650]
    if mode == "waterworks" and "станци" in head and "аэрации" in head and published.year == asked.year:
        if re.search(r"внепланово проверяет|начал\w* внепланов\w* проверк", head):
            yield 0, published
        if re.search(r"первый этап реконструкции[^.!?]{0,85}завершен", head):
            yield 1, published
    if mode == "cash" and "нижн" in head and ("проезд" in head or "транспорт" in head):
        first = re.search(rf"с\s+({DAY})[^.!?]{{0,150}}больше нельзя будет расплатиться налич", head)
        if first:
            day = dated(first[1], published.year)
            if day and published <= day:
                yield 0, day
        moved = re.search(rf"вместо\s+({DAY})\s+(20\d\d)\s+года\s+он состоится\s+(?:только\s+)?({DAY})\s+(20\d\d)", head)
        if moved and "перенесли" in head:
            if day := dated(moved[3], int(moved[4])):
                yield 1, day
    if mode == "student_fare" and re.search(r"электричк|пригородн\w* поезд", head) and re.search(r"учащ|школьник|студент", head):
        end = re.search(rf"по\s+({DAY})\s+(20\d\d)\s+года включительно", head)
        if end and published.year == asked.year - 1 and int(end[2]) == asked.year:
            if day := dated(end[1], int(end[2])):
                yield 0, day
        renewal = re.search(rf"с\s+({DAY})[^.!?]{{0,90}}(?:возобновля\w*|возобновил\w*)[^.!?]{{0,70}}скидк", head)
        if renewal and published.year == asked.year:
            if day := dated(renewal[1], published.year):
                yield 1, day
    if mode == "surgery" and "сосудист" in head:
        if "больницы №50" in head and "стентир" in head and "откроется" in head and "планы" in head:
            yield 0, published
        if re.search(r"открыли\s+сосудист\w*\s+центр|торжественно открыл\w*\s+сосудист\w*\s+центр", head) and re.search(
            r"внииэф|саров\w*|больниц\w*\s*№\s*50", head
        ):
            yield 1, published
    if mode == "transfer" and "сосудист" in head and "дзержинск" in head:
        if "переедет" in head and re.search(r"ближайших шести месяцев|за полгода", head) and "вой" in head:
            yield 0, offset_months(published, 6)
        if re.search(r"сосудист\w* центр[^.!?]{0,35}\s+открыт|сосудист\w* центр в бсмп[^.!?]{0,75}прошел аудит", head) and "бсмп" in head:
            yield 1, published
    if mode == "park" and "нижегородское поволжье" in head:
        if "скоро у нас появится национальный парк" in head and "запланировано" in head:
            yield 0, published
        signed = re.search(rf"документ об этом\s+({DAY})\s+подписал", head)
        if signed and "правительство россии" in head:
            if day := dated(signed[1], published.year):
                yield 1, day
    if mode == "power_decision" and "росатом" in head and re.search(r"нижегородск|в \[имя\] области", head):
        if "подтвердил отсутствие планов строить аэс" in head:
            yield 0, published
        if re.search(r"область заинтересована[^.!?]{0,110}атомн\w* электростанци", head):
            yield 1, published
    if mode == "riverbank" and "левого берега" in head and "сатис" in head:
        if "саров" in head and re.search(r"получит[^.!?]{0,130}благоустройств", head) and "минстрой" in head and "конкурс" in head:
            yield 0, published
        if re.search(r"начались работы по благоустройству левого берега|работы по благоустройству левого берега[^.!?]{0,55}начал", head):
            yield 1, published
    if mode == "school21" and re.search(r"школ\w* 21", head) and "нижн" in head:
        if "стартовал прием заявок" in head:
            yield 0, published
        if "сбербанк" in head and re.search(r"открыли на бывших площадях intel|открыли[^.!?]{0,100}тургенев", head):
            yield 1, published
    if mode == "metro" and "двигатель революции" in head:
        if "работы стартовали сегодня" in head and ("навес" in head or "павильон" in head):
            yield 0, published
        opened = re.search(rf"({DAY})\s+(?:в\s+\d{{1,2}}[.:]\d{{2}}\s+)?открылись сходы №\s*5\s+и\s+7", head)
        if opened:
            if day := dated(opened[1], published.year):
                yield 1, day
    if mode == "funicular" and "фуникул" in head and "кремл" in head:
        if published.year == asked.year and published.month == 4 and 20 <= published.day:
            plan = re.search(rf"(?:завершить до|новая дата\s*[-–—])\s+({DAY})", head)
            if plan and "перенес" in head:
                if day := dated(plan[1], published.year):
                    yield 0, day
        if re.search(r"торжественно открылся фуникулер|фуникулер[^.!?]{0,70}торжественно открыл", head):
            yield 1, published
    if mode == "concert" and "дзержинск" in head and re.search(r"shaman|шаман", head):
        if published.year == asked.year - 1 and re.search(r"с концертом приезжает\s+(?:shaman|шаман)", head) and "билет" in head:
            yield 0, published
        if published.year == asked.year and re.search(r"(?:shaman|шаман)\s+зажег вчера|вчера[^.!?]{0,95}концерт", head):
            yield 1, published - timedelta(days=1)


def calculate(mode, asked, unit, docs):
    dates = [defaultdict(list), defaultdict(list)]
    for pid, published, text in docs:
        if published <= asked:
            for role, day in clocks(mode, published, text, asked):
                if day <= asked or mode == "cash":
                    dates[role][day].append(pid)
    left, right = dates
    if not left or not right:
        return None
    if mode in {"cash", "student_fare", "transfer", "park", "concert", "funicular", "metro"} and len(right) != 1:
        return None
    begin = min(left)
    ends = [day for day in right if begin < day]
    if not ends:
        return None
    end = min(ends)
    postponed = []
    if mode == "concert":
        postponed = [pid for pid, day, text in docs if begin < day < end and "дзержинск" in text
                     and "билеты остаются действительными" in text and f"{end.day} апреля" in text]
        if not postponed:
            return None
    if unit == "полных месяцев":
        amount = (end.year - begin.year) * 12 + end.month - begin.month - (end.day < begin.day)
    else:
        amount = (end - begin).days
    proof = list(dict.fromkeys([left[begin][0], right[end][0], *left[begin][1:], *right[end][1:], *postponed[:1]]))[:5]
    return dict(mode=mode, start=begin.isoformat(), end=end.isoformat(), answer=str(amount), evidence=proof)


def run():
    parts = ("train", "test")
    sources = [BASE / f"{part}.csv" for part in parts]
    questions = [read(DATA / f"{part}.csv") for part in parts]
    frames = [read(path) for path in sources]
    specs = {qid: (kind, date.fromisoformat(row["asked_at"]), row["unit"]) for table in questions
             for qid, row in table.items() if (kind := classify(row))}
    table = pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date", "text"])
    texts = pc.utf8_lower(table["text"])
    tools = {kind: [(row["post_id"], date.fromisoformat(str(row["date"])), normalize(row["text"]))
                    for row in table.filter(pc.match_substring_regex(texts, SEARCH[kind])).to_pylist()]
             for kind in sorted({kind for kind, _, _ in specs.values()})}
    offers = {qid: offer for qid, (kind, asked, unit) in specs.items()
              if (offer := calculate(kind, asked, unit, tools[kind]))}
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

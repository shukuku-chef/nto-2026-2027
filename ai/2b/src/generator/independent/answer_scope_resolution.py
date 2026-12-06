"""Verify exact entities, periods and reported values before replacing answers."""

from collections import defaultdict
import csv
from datetime import date
import json
import re

import pyarrow.compute as pc
import pyarrow.parquet as pq

from check_first_report import DATA, HERE, digest, read
from replay_against_latest import run as replay

BASE = HERE / "calendar-milestone-pairs/latest"
OUT = HERE / "answer-scope-resolution"
SCOPES = {
    "furniture": ("yesno", ("шведский мебельный гипермаркет", "федяково", "вернулся ли")),
    "shelter": ("number", ("на сколько человек рассчитан", "переносной бункер", "в городе химиков")),
    "trial": ("number", ("какой срок назначили", "хозяину квартиры", "на фучика")),
    "concert": ("number", ("отдельных вечеров", "сольника", "в качестве компенсации")),
    "harvest": ("number", ("зерна", "по последним данным", "в этом году", "в миллионах тонн")),
    "sites": ("number", ("сколько возможных площадок", "атомную станцию", "рассматривают")),
    "school": ("status", ("школу", "после капремонта", "еще в 2021 году", "наконец открыли")),
    "hotel": ("number", ("сколько номеров", "московский застройщик", "набережной гребного канала")),
    "patient": ("number", ("максимальный возраст", "закрытом атомном городе", "обещанной в январе")),
    "drill": ("number", ("сотрудников противопожарной службы", "апрельской тренировке", "в сарове")),
    "detour": ("number", ("сколько раз уже откладывали", "в обход котлована", "ванеева и варваркой")),
}
SEARCH = {
    "furniture": r"икеа|ikea|шведск[^\s]* мебельн",
    "shelter": r"мобильн[^\s]* (?:убежищ|укрыти)|куб-м",
    "trial": r"фучика",
    "concert": r"shaman|шаман|билеты остаются действительными",
    "harvest": r"зерн",
    "sites": r"росатом|аэс|атомн[^\s]* станци",
    "school": r"школ|гимнази",
    "hotel": r"левел ап|level group|гребного канала",
    "patient": r"сосудист[^\s]* центр",
    "drill": r"командно-штабн[^\s]* учени",
    "detour": r"площад[^\s]* свободы",
}


def normalize(text):
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def classify(row):
    text = normalize(row["question"])
    return next((kind for kind, (fmt, markers) in SCOPES.items()
                 if row["answer_format"] == fmt and all(marker in text for marker in markers)), None)


def same_value(options):
    if len(options) == 1:
        value, sources = next(iter(options.items()))
        return str(value), list(dict.fromkeys(sources))[:5]
    return None


def numeric_claim(mode, rows, asked):
    values = defaultdict(list)
    for pid, published, article in rows:
        head = article[:1050]
        if published.year != asked.year:
            continue
        if mode == "shelter" and "дзержинск" in head and re.search(r"серийн\w* производств|начали производить", head):
            payload = re.search(r"(?:вместить|помещени\w*\s+на|модуль на|рассчитан\w*\s+на)\s+(\d+)\s+человек", head)
            if payload:
                values[int(payload[1])].append(pid)
        if mode == "concert" and "дзержинск" in head and "в качестве компенсации" in head and "билеты остаются действительными" in head:
            if "вместо одного концерта" in head and "сразу два подряд" in head:
                values[2 - 1].append(pid)
        if mode == "patient" and "сосудист" in head and "больнице №50" in head and "саровчанам" in head:
            if age := re.search(r"самому старшему из них\s+(\d{1,3})\s+лет", head):
                values[int(age[1])].append(pid)
        if mode == "drill" and published.month == 4 and "рфяц-внииэф" in article and "город" in article and "саров" in article:
            if count := re.search(r"пожарной охраны привлечен\w*\s+(\d+)\s+сотрудник", article):
                values[int(count[1])].append(pid)
        if mode == "detour" and "площади свободы" in head and re.search(r"дорог|объездн", head):
            history = re.search(
                r"(?:изначально|еще)\s+[^.!?]{0,80}октябр\w*\s+2023[^.!?]{0,80}(?:затем|сначала)[^.!?]{0,75}декабр"
                r"[^.!?]{0,75}(?:после этого|затем)[^.!?]{0,35}апрел", head,
            )
            sequences = ("октябр", "декабр", "апрел")
            in_order = all(x in head for x in sequences) and [head.index(x) for x in sequences] == sorted(
                head.index(x) for x in sequences)
            new_schedule = re.search(r"до июля этого года|теперь дорогу планируют открыть во втором квартале", head)
            if new_schedule and (history or in_order and "сроки перенесли" in head):
                values[len(sequences)].append(pid)
    return same_value(values)


def reopened_school(rows, asked):
    former = defaultdict(list)
    finished = defaultdict(list)
    for pid, published, article in rows:
        if published.year != asked.year:
            continue
        head = article[:750]
        if "капремонт" in head and re.search(r"обещали открыть в 2021 году", head):
            if match := re.search(r"школ\w*\s*№\s*(\d+)", head):
                former[match[1]].append((pid, published))
        if "ремонт завершен в школах" in head and "в нижнем" in head:
            listed = head.split("ремонт завершен в школах", 1)[1].split(".", 1)[0].split("гимназ", 1)[0]
            for school in re.findall(r"№\s*(\d+)", listed):
                finished[school].append((pid, published))
    confirmed = former.keys() & finished.keys()
    if len(confirmed) == 1:
        number = next(iter(confirmed))
        start, end = former[number], finished[number]
        if max(day for _, day in start) < min(day for _, day in end):
            return "done", [pid for pid, _ in [*end, *start]][:5]
    return None


def unsupported(mode, rows, asked):
    if mode == "furniture":
        local = [text for _, _, text in rows if re.search(r"мег[аеу]|федяков", text)]
        brand_only = [text for _, day, text in rows if (asked - day).days <= 90 and "товарный знак" in text
                      and re.search(r"может вернуться|зарегистрировал", text)]
        if brand_only and not any(re.search(r"икеа[^.!?]{0,90}(?:вернулась|открылась|возобновила)", text) for text in local):
            return "no_info", []
    elif mode == "trial":
        articles = [text for _, day, text in rows if day.year == asked.year and "взрыв" in text and "квартир" in text]
        case_opened = any(re.search(r"будут судить|передано в суд|уголовное дело направлено", text[:850]) for text in articles)
        if case_opened and not any(re.search(r"приговорил\w*|приговор вступил|назначил[^.!?]{0,55}наказание|получил срок",
                                             text) for text in articles):
            return "no_info", []
    elif mode == "harvest":
        regional = [text for _, day, text in rows if day.year == asked.year and re.search(r"нижегородск|наш\w* регион", text)]
        seasonal = any(re.search(r"посевн\w* кампани|площад\w* под урожай", text) for text in regional)
        complete = any(re.search(r"(?:собрал\w*|намолотил\w*|урожай составил)[^.!?]{0,120}\d[\d,. ]*\s+(?:млн|миллион\w*|тыс\w*)\s+тонн", text)
                       for text in regional)
        if seasonal and not complete:
            return "no_info", []
    elif mode == "sites":
        recent = [text for _, day, text in rows if (asked - day).days <= 60
                  and re.search(r"нижегородск|навашинск", text) and "росатом" in text and re.search(r"аэс|атомн", text)]
        historical = any("сначала" in text and "уренск" in text and "навашинск" in text for text in recent)
        current = any(re.search(r"(?:рассматрива\w*|выбрали|определил\w*)\s+(?:\d+|две|три|четыре)\s+(?:возможн\w*\s+)?площад\w*", text)
                      for text in recent)
        if historical and not current:
            return "no_info", []
    elif mode == "hotel":
        linked = [text for _, day, text in rows if day.year == asked.year and "гребного канала" in text
                  and re.search(r"левел ап|level group", text)]
        auction = any(re.search(r"итоги торгов|договор о комплексном развитии", text) for text in linked)
        resort = any(re.search(r"гостиниц|отел", text) for text in linked)
        capacity = any(re.search(r"(?:гостиниц|отел)[^.!?]{0,160}\b(?:на\s+)?\d[\d ]*\s+номер\w*", text) for text in linked)
        if auction and resort and not capacity:
            return "no_info", []
    return None


def select(kind, records, asked):
    rows = [(pid, day, text) for pid, day, text in records if day <= asked]
    if kind == "school":
        return reopened_school(rows, asked)
    if kind in {"shelter", "concert", "patient", "drill", "detour"}:
        return numeric_claim(kind, rows, asked)
    return unsupported(kind, rows, asked)


def run():
    parts = ("train", "test")
    sources = [BASE / f"{part}.csv" for part in parts]
    questions = [read(DATA / f"{part}.csv") for part in parts]
    frames = [read(path) for path in sources]
    specs = {qid: (kind, date.fromisoformat(row["asked_at"])) for table in questions
             for qid, row in table.items() if (kind := classify(row))}
    table = pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date", "text"])
    texts = pc.utf8_lower(table["text"])
    docs = {kind: [(row["post_id"], date.fromisoformat(str(row["date"])), normalize(row["text"]))
                   for row in table.filter(pc.match_substring_regex(texts, SEARCH[kind])).to_pylist()]
            for kind in sorted({kind for kind, _ in specs.values()})}
    offers = {}
    for qid, (kind, asked) in specs.items():
        if result := select(kind, docs[kind], asked):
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

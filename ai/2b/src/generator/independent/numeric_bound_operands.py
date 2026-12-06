"""Compute amounts from reports that identify both operands and their roles."""

from collections import defaultdict
import csv
from datetime import date
from decimal import Decimal
import json
import re

import pyarrow.compute as pc
import pyarrow.parquet as pq

from check_first_report import DATA, HERE, digest, read
from replay_against_latest import run as replay

BASE = HERE / "choice-verified-events/latest"
OUT = HERE / "numeric-bound-operands"
NUMBER = r"(\d{1,3}(?: \d{3})+|\d+(?:[,.]\d+)?)"
THOUSANDS = r"\s+тыс(?:\.|яч\w*)"
MONEY = r"\s*(?:руб\w*|₽)"
SEARCH = {
    "arc": r"триумфальн[^\s]* арк",
    "cellular": r"ростелеком",
    "family": r"жилищн[^\s]* сертификат",
    "anniversary": r"юбил|совместной жизни",
    "wage": r"удален|работать из дома",
    "snow_ratio": r"мм снега",
    "medals": r"шашист|дамками",
    "road_price": r"м[-–]12",
    "funicular": r"фуникул",
}


def normalize(text):
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def quantity(value):
    return Decimal(value.replace(" ", "").replace(",", "."))


def classify(row):
    if row["answer_format"] != "number":
        return None
    text = normalize(row["question"])
    cases = (
        ("arc", ("миллионов рублей", "воссоздание старинной арки", "ярмарку в 1896")),
        ("cellular", ("на сколько меньше", "вышки 4g", "весенней партии", "февральской")),
        ("family", ("насколько меньше", "многодетных семей", "жилищный сертификат", "первой половине", "чем")),
        ("anniversary", ("меньшему из двух юбилеев", "добавленных в список выплат", "в августе")),
        ("wage", ("прибавка в рублях", "месячному доходу", "не надо ездить в офис", "январь–сентябрь")),
        ("snow_ratio", ("во сколько раз", "в виде белых хлопьев", "город химиков", "те же восемь")),
        ("medals", ("лето", "саровских", "с дамками", "вторые и третьи места вместе")),
        ("road_price", ("на сколько", "обычной машины", "новой скоростной трассе", "знаменитого своими гусями")),
        ("funicular", ("в одну сторону", "на подъемнике", "выставке 1896 года")),
    )
    for mode, markers in cases:
        if all(marker in text for marker in markers):
            return mode
    return None


def one(options):
    if len(options) == 1:
        value, refs = next(iter(options.items()))
        return value, list(dict.fromkeys(refs))
    return None


def observe(mode, text, published, asked):
    head = text[:830]
    age = (asked - published).days
    if mode == "arc" and 0 <= age < 85 and "арки" in head and re.search(r"бюджет|реконструкц", head):
        headline = re.search(rf"(?:на восстановление|на восстановлени\w*|воссоздани\w*)[^.!?]{{0,150}}?\b{NUMBER}\s+миллион\w*\s+руб", head)
        if headline:
            total = quantity(headline[1])
            details = [quantity(m[1]) for m in re.finditer(rf"\b{NUMBER}\s+миллион\w*", head[headline.end():headline.end() + 220])]
            if len(details) >= 2 and sum(details[:2]) == total:
                yield 0, (total, details[0], details[1])
    if mode == "cellular" and published.year == asked.year and 2 <= published.month <= 5 and "ростелеком" in head:
        if "4g" in head and "установил" in head and "области" in head:
            hit = re.search(r"\b(\d{1,2}|десяти|пяти|семи)\s+(?:малых\s+)?населенных пунктах", head)
            if hit:
                amount = quantity(hit[1]) if hit[1].isdigit() else dict(десяти=10, пяти=5, семи=7)[hit[1]]
                yield 0 if published.month == 2 else 1, amount
    if mode == "family" and published.year in (asked.year - 1, asked.year) and published.month == 7:
        if "многодетн" not in head or not re.search(r"с начала|январе-июне|полугоди", head):
            return
        pattern = rf"\b{NUMBER}\s+сем(?:ей|ь\w*)[^.!?]{{0,50}}?(?:сертификат|вручил)"
        half_year = re.split(r"общие итоги программы|с момента запуска|за все время", head, maxsplit=1)[0]
        for hit in re.finditer(pattern, half_year):
            value = quantity(hit[1])
            if 0 < value < 10000:
                yield 0 if published.year < asked.year else 1, value
    if mode == "anniversary":
        if published.year == asked.year - 1 and published.month == 8 and re.search(r"заксобрани|депутат", head):
            hit = re.search(r"проживш\w+\s+в\s+браке\s+(\d{2})\s+и\s+(\d{2})\s+лет", head)
            if hit and ("юбил" in head or "выплат" in head):
                yield 0, min(int(hit[1]), int(hit[2]))
        if published.year == asked.year and 0 <= age <= 45 and "получили выплаты" in head:
            for hit in re.finditer(rf"к\s+(\d{{2}})-летн\w*\s+юбиле\w*[^.!?]{{0,70}}?[-—–]\s*{NUMBER}\s+супружеск\w*", head):
                yield 1, (int(hit[1]), quantity(hit[2]))
    if mode == "wage" and 0 <= age <= 40 and "с января по сентябрь" in head and "нижн" in head:
        hit = re.search(rf"удаленн\w* сотрудник\w*[^.!?]{{0,70}}?{NUMBER}{THOUSANDS}{MONEY}\s+против\s+{NUMBER}{THOUSANDS}\s+в прошлом году", head)
        if hit:
            yield 0, tuple(map(quantity, hit.groups()))
    if mode == "snow_ratio" and "дзержинск" in head and published.year == asked.year and published.month == 1:
        hit = re.search(rf"с 1 января[^.!?]{{0,95}}?выпало\s+{NUMBER}\s+мм снега"
                        rf".{{0,320}}?в прошлом году.{{0,95}}?с 1 по 8 января[^.!?]{{0,75}}?{NUMBER}\s+мм", head)
        if hit:
            yield 0, tuple(map(quantity, hit.groups()))
    if mode == "medals" and "саровск" in head and "шашист" in head and published.year == asked.year and published.month == 9:
        hit = re.search(rf"{NUMBER}\s+медал\w*[^.!?]{{0,55}}?{NUMBER}\s+золот\w*"
                        rf"[^.!?]{{0,45}}?{NUMBER}\s+серебр\w*[^.!?]{{0,45}}?{NUMBER}\s+бронз\w*", head)
        if hit:
            values = tuple(map(quantity, hit.groups()))
            if values[0] == sum(values[1:]):
                yield 0, values
    if mode == "road_price" and 0 <= age <= 20 and ("тариф" in head or "проиндексировал" in head) and "легков" in head:
        hit = re.search(rf"москва\s+[-—–]\s+арзамас\s+[-—–]\s+{NUMBER}\s*(?:руб\w*|₽)\s*\([^)]{{0,65}}?{NUMBER}(?:\s*руб\w*)?\)", head)
        if hit:
            yield 0, tuple(map(quantity, hit.groups()))
    if mode == "funicular" and 0 <= age <= 20 and "кремл" in head and "фуникул" in head:
        if re.search(r"торжественн\w* открыл\w*|открылся|заработал|вновь работает|поездка", head):
            for hit in re.finditer(rf"{NUMBER}{MONEY}\s+в одну сторону|в одну сторону\s+[-—–]?\s*(?:обойдется в|стоит)?\s*{NUMBER}{MONEY}", head):
                yield 0, quantity(hit[1] or hit[2])


def combine(mode, results):
    first, second = results
    if mode == "anniversary":
        choice = one(first)
        if choice:
            year, start = choice
            second = {amount: refs for (anniv, amount), refs in second.items() if anniv == year}
            found = one(second)
            if found:
                amount, finish = found
                return amount, [start[0], finish[0], *start[1:], *finish[1:]]
        return None
    a = one(first)
    if mode in ("cellular", "family"):
        b = one(second)
        if a and b and a[0] > b[0]:
            return a[0] - b[0], [a[1][0], b[1][0], *a[1][1:], *b[1][1:]]
        return None
    if not a:
        return None
    value, refs = a
    if mode == "arc":
        return value[0], refs
    if mode in ("wage", "road_price"):
        return (value[0] - value[1]) * (1000 if mode == "wage" else 1), refs
    if mode == "snow_ratio" and value[1] > 0 and len(refs) >= 2:
        return value[0] / value[1], refs
    if mode == "medals":
        return value[2] + value[3], refs
    if mode == "funicular" and len(refs) >= 2:
        return value, refs
    return None


def run():
    parts = ("train", "test")
    sources = [BASE / f"{part}.csv" for part in parts]
    frames = [read(path) for path in sources]
    questions = [read(DATA / f"{part}.csv") for part in parts]
    specs = {qid: (mode, date.fromisoformat(row["asked_at"])) for table in questions
             for qid, row in table.items() if (mode := classify(row))}
    table = pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date", "text"])
    texts = pc.utf8_lower(table["text"])
    records = {mode: [(row["post_id"], date.fromisoformat(str(row["date"])), normalize(row["text"]))
                      for row in table.filter(pc.match_substring_regex(texts, SEARCH[mode])).to_pylist()]
               for mode in sorted({mode for mode, _ in specs.values()})}
    offers = {}
    for qid, (mode, asked) in specs.items():
        results = [defaultdict(list), defaultdict(list)]
        for pid, published, text in records[mode]:
            if published <= asked:
                for position, value in observe(mode, text, published, asked):
                    results[position][value].append(pid)
        if result := combine(mode, results):
            amount, refs = result
            offers[qid] = dict(mode=mode, answer=format(amount, ".12g"), evidence=refs[:5])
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

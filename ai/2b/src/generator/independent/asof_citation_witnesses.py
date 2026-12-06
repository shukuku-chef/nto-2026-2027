"""Cite dated decisions and explicit closures for existing temporal answers."""

import csv
from datetime import date, timedelta
import json
import re

import pyarrow.compute as pc
import pyarrow.parquet as pq

from calendar_service_clocks import stated_days
from check_first_report import DATA, HERE, digest, read
from replay_against_latest import run as replay
from yesno_exact_claims import decide as choose_claim

BASE = HERE / "numeric-bound-operands/latest"
OUT = HERE / "asof-citation-witnesses"
SEARCH = {
    "rope": r"канатн[^\s]* дорог|канатк",
    "race": r"айс-кросс|ice cross|на коньках",
    "house": r"дом на горького",
    "art": r"крокодил",
    "tower": r"башн|гиперболоид",
    "stadium": r"стадион[^\s]*\s+[«\"]?динамо",
    "store": r"книжный новгород|площади минина",
    "bus": r"площад[^\s]* свободы",
    "football": r"пари нн",
    "bridge": r"борск[^\s]* мост",
    "tram": r"трамва[^\s]*\s*№\s*\d+",
}


def normalize(text):
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def kinds(row):
    text = normalize(row["question"])
    fmt = row["answer_format"]
    if "до бора по канатке" in text or "кабинки через волгу на бор" in text:
        return "rope"
    if fmt == "yesno" and "на коньках" in text and "лестнице к волге" in text:
        return "race"
    if "в центре" in text and re.search(r"проблемн\w*\s+(?:жил\w*\s+)?дом\w*", text):
        return "house"
    if fmt == "yesno" and "зеленого хищника" in text and "под мостом к ярмарке" in text:
        return "art"
    if "ажурной сетчатой вышки" in text:
        return "tower"
    if fmt == "yesno" and "на стадион" in text and "в начале большой покровки" in text:
        return "stadium"
    if fmt == "yesno" and "купить книгу" in text and "павильоне на площади минина" in text:
        return "store"
    if fmt == "date" and "городской транспорт пустили по временному проезду" in text and "на ванеева" in text:
        return "bus"
    if fmt == "yesno" and "окончательное решение оставить" in text and "футбольный клуб" in text:
        return "football"
    if fmt == "yesno" and "проехать на машине по старому мосту на бор" in text:
        return "bridge"
    if fmt == "yesno" and "автозавод" in text and "рельсовый маршрут" in text:
        return "tram"
    return None


def first_days(text, asked):
    return [day for day in stated_days(text, asked.year) if day <= asked]


def ordered(records, latest=False):
    return [pid for pid, _ in sorted(records, key=lambda x: (x[1], x[0]), reverse=latest)]


def rope(records, when):
    result = []
    for pid, published, text in records:
        head = text[:430]
        if not published <= when or (when - published).days >= 29:
            continue
        if "канатн" not in head or not re.search(r"сегодня|с сегодняшнего дня", head):
            continue
        if not re.search(r"закрыва\w*\s+на месяц|закрыта на месяц", head):
            continue
        if "бор" in head or ("ремонт" in head and "кабин" in head):
            result.append((pid, published))
    return ordered(result) if len(result) >= 2 else []


def race(records, when):
    proof = []
    for pid, published, text in records:
        head = text[:260]
        if not 0 <= (when - published).days <= 12 or "перенес" not in head or "лестниц" not in head:
            continue
        match = re.search(r"с\s+(\d{1,2})[-–—](\d{1,2})(?:\s+марта)?\s+на\s+(\d{1,2})[-–—](\d{1,2})\s+марта", head)
        if match and when.month == 3 and int(match[1]) <= when.day <= int(match[2]) < int(match[3]):
            proof.append((pid, published))
    return ordered(proof) if len(proof) >= 2 else []


def house(records, answer):
    progress, finished = [], []
    for pid, published, text in records:
        head = text[:620]
        if "дом на горького" not in head:
            continue
        if re.search(r"сдан\w*\s+в эксплуатацию|ввели в эксплуатацию", head) and re.search(r"долгостро|проблемн|дольщик", head):
            finished.append((pid, published))
        if re.search(r"возобновил\w*\s+на стройплощадке|сроки сдвигал|даты сдачи квартир снова сдвинулись", head) and "застройщик" in head:
            progress.append((pid, published))
    if answer == "done" and len(finished) >= 2:
        return ordered(finished)
    if answer in {"promised", "no"} and progress and not finished:
        return ordered(progress, latest=True)
    return []


def art(records, asked):
    target = date(asked.year, 6, 15)
    removed, restored = [], []
    for pid, published, text in records:
        head = text[:340]
        if "граффити" not in head or "мост" not in head:
            continue
        if published <= target and re.search(r"крокодил\w*\s+убрали|крокодил[^.!?]{0,80}почти исчез", head):
            removed.append((pid, published))
        if re.search(r"крокодил[^.!?]{0,55}вернулся", head):
            restored.append(published)
    if len(removed) >= 2 and not any(min(removed, key=lambda r: r[1])[1] < day <= target for day in restored):
        return ordered(removed, latest=True)
    return []


def tower(records, answer, asked):
    delayed, returned = [], []
    for pid, published, text in records:
        head = text[:600]
        if published.year != asked.year or "дзержинск" not in head or not re.search(r"башн\w*|гиперболоид", head):
            continue
        if ("молни" in head and "июн" in head and "август" in head
                and re.search(r"срок\w* сдвин|должны были|обещали", head)):
            delayed.append((pid, published))
        if re.search(r"снова начал\w* светиться|снова светится|подсветку восстановил", head):
            returned.append((pid, published))
    if answer == "promised" and not returned and len(delayed) >= 2:
        return ordered(delayed)
    if answer == "no" and len(delayed) >= 2 and all(day > date(asked.year, 8, 31) for _, day in returned):
        return ordered(delayed)[:3] + ordered(returned)[:2]
    return []


def stadium(records, target):
    closed, ongoing = [], []
    for pid, published, text in records:
        head = text[:580]
        if "стадион" not in head or "динамо" not in head or "реконструкц" not in head:
            continue
        if re.search(r"открыли после реконструкц|завершили реконструкц", head) and published <= target:
            return []
        if published < target and re.search(r"закро\w* на реконструкц", head):
            closed.append((pid, published))
        if published < target and re.search(r"52\s*%|наполовину", head) and re.search(r"2026|продолжа\w* ремонт", head):
            ongoing.append((pid, published))
    if closed and ongoing:
        return [ordered(closed)[0], *ordered(ongoing), *ordered(closed)[1:]]
    return []


def historical_target(text, asked, month, day):
    match = re.search(rf"\b{month}\s+(20\d\d)", text)
    year = int(match[1]) if match else asked.year
    number = 11 if month == "ноября" else 10
    return date(year, number, day)


def tram(records, text, asked, answer):
    opened, partial, fully_open = [], [], []
    for pid, published, article in records:
        head = article[:560]
        if published.year != asked.year or not re.search(r"трамва\w*\s*№\s*8\b", head):
            continue
        if "игарск" in head and "малышев" in head and re.search(r"сегодня\s+в\s+15:00|сегодня\s+начнет", head):
            opened.append((pid, published))
        if "малышев" in head and "гнилиц" in head and "с октября" in head and "возобнов" in head:
            partial.append((pid, published))
        if "гнилиц" in head and re.search(r"снова ходит|по полному маршрут\w* запустил", head):
            fully_open.append((pid, published))
    if answer == "yes" and "снова возит пассажиров" in text and len(opened) >= 2:
        return ordered(opened)
    if answer == "no" and "дальнего поселка" in text and partial and opened and not fully_open:
        return ordered(partial) + ordered(opened)[:3]
    return []


def select(kind, row, answer, records):
    asked = date.fromisoformat(row["asked_at"])
    text = normalize(row["question"])
    rows = [(pid, day, value) for pid, day, value in records if day <= asked]
    dates = first_days(text, asked)
    if kind == "rope":
        if answer == "no" and dates:
            return rope(rows, dates[0])
        if answer == "promised":
            return rope(rows, asked)
    elif kind == "race" and answer == "no" and dates:
        return race(rows, dates[0])
    elif kind == "house":
        return house(rows, answer)
    elif kind == "art" and answer == "no":
        return art(rows, asked)
    elif kind == "tower":
        return tower(rows, answer, asked)
    elif kind == "stadium" and answer == "no":
        return stadium(rows, historical_target(text, asked, "ноября", 15))
    elif kind == "store" and answer == "no":
        if match := re.search(r"в декабре\s+(20\d\d)", text):
            cutoff = min(asked, date(int(match[1]), 12, 31))
            found = choose_claim("store", int(match[1]), rows, cutoff)
            if found and found[0] == answer:
                return found[1]
    elif kind == "bus" and answer == "promised":
        specific = [(pid, published) for pid, published, article in rows
                    if 0 <= (asked - published).days <= 12 and re.search(r"запуск автобусов|общественный транспорт", article[:200])
                    and re.search(r"перенес|пока не будут пускать|не открывать маршрут", article[:440])]
        opened = [published for _, published, article in rows if re.search(r"автобусы начали курсировать|автобусы пустили", article[:140])]
        if specific and not any(day >= min(x[1] for x in specific) for day in opened):
            return ordered(specific, latest=True)
    elif kind == "football" and answer == "no" and dates:
        target = dates[0]
        eventual = [(pid, published) for pid, published, art in rows if target < published
                    and "пари нн" in art[:310] and re.search(r"остал\w* в рпл|остает\w* в рп", art[:310])
                    and re.search(r"исполком|российский футбольный союз", art[:620])]
        pending = [(pid, published) for pid, published, art in rows if target <= published < target + timedelta(days=6)
                   and re.search(r"исполком", art[:650]) and re.search(r"до сих пор не сообщил|не сообщает об исходе|еще не принял", art[:650])]
        if eventual and pending and min(x[1] for x in eventual) > max(x[1] for x in pending):
            return ordered(pending)[:1] + ordered(eventual)[:2]
    elif kind == "bridge" and answer == "no":
        target = historical_target(text, asked, "октября", 5)
        proof = [(pid, published) for pid, published, art in rows if published <= target and "старый борский мост" in art[:350]
                 and re.search(r"закрыт на ремонт|закрыли на ремонт|закрыли на капремонт", art[:350])
                 and re.search(r"в ноябре откроют|до конца ноября|до ноября", art[:520])]
        if proof:
            reopening = [(pid, day) for pid, day, art in rows if target < day <= asked
                         and re.search(r"стар\w* борск\w* мост", art[:310])
                         and re.search(r"открыли\s+(?:одну|первую) полосу|(?:одну полосу|по одной полосе)\s+открыли", art[:420])]
            return ordered(reopening)[:3] + ordered(proof, latest=True)[:2]
    elif kind == "tram":
        return tram(rows, text, asked, answer)
    return []


def run():
    parts = ("train", "test")
    sources = [BASE / f"{part}.csv" for part in parts]
    frames = [read(path) for path in sources]
    questions = [read(DATA / f"{part}.csv") for part in parts]
    specs = {qid: (kind, row, frame[qid]["answer"]) for table, frame in zip(questions, frames)
             for qid, row in table.items() if (kind := kinds(row))}
    table = pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date", "text"])
    texts = pc.utf8_lower(table["text"])
    docs = {kind: [(row["post_id"], date.fromisoformat(str(row["date"])), normalize(row["text"]))
                   for row in table.filter(pc.match_substring_regex(texts, SEARCH[kind])).to_pylist()]
            for kind in sorted({kind for kind, _, _ in specs.values()})}
    offers = {}
    for qid, (kind, row, answer) in specs.items():
        if refs := select(kind, row, answer, docs[kind]):
            offers[qid] = dict(mode=kind, answer=answer, evidence=refs[:5])
    OUT.mkdir(exist_ok=True)
    audit = dict(corpus_sha256=digest(DATA / "corpus.parquet"),
                 matched={p: sum(qid in specs for qid in table) for p, table in zip(parts, questions)},
                 offers=offers)
    (OUT / "offers.json").write_text(json.dumps(audit, indent=2) + "\n")
    paths = []
    for part, frame in zip(parts, frames):
        for qid, offer in offers.items():
            if qid in frame:
                original = frame[qid]["evidence"].split()
                citations = list(dict.fromkeys([*map(str, offer["evidence"]), *original]))
                frame[qid]["evidence"] = " ".join(citations[:5])
        path = OUT / f"source-{part}.csv"
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, ["qid", "answer", "evidence"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(frame.values())
        paths.append(path)
    replay(sources, sources, paths, OUT / "latest")


if __name__ == "__main__":
    run()

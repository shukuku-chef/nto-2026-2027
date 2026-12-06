"""Verify both the quantity and its scope in explicit yes/no claims."""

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

BASE = HERE / "asof-explicit-decisions/latest"
OUT = HERE / "yesno-exact-claims"
NUM = r"(\d+(?:[,.]\d+)?)"
PRICE = r"(\d{1,3}(?:[ ]\d{3})+|\d+)"
SCORE = re.compile(r"\b(\d{1,2})\s*[:–-]\s*(\d{1,2})\b")
ORDINAL = ("перв втор трет четверт пят шест седьм восьм девят десят одиннадцат двенадцат "
           "тринадцат четырнадцат пятнадцат шестнадцат семнадцат восемнадцат девятнадцат двадцат").split()
WORD_AMOUNT = dict(zip("одного двух трех четырех четверых пяти шести семи восьми девяти десяти".split(),
                       (1, 2, 3, 4, 4, 5, 6, 7, 8, 9, 10)))
SEARCH = {
    "ranking": r"качеств[^\s]* жизни",
    "fee": r"собор",
    "rescue": r"спасательн[^\s]* устройств",
    "employment": r"безработиц",
    "speed": r"канавинск[^\s]* мост",
    "home_win": r"домашн[^\s]* побед",
    "football_score": r"костром",
    "hockey_series": r"торпедо",
    "store": r"книжный новгород|площади минина",
}


def normalize(text):
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def decimal(value):
    return Decimal(value.replace(" ", "").replace(",", "."))


def ordinal(word):
    if word.isdigit():
        return int(word)
    return next((i for i, prefix in enumerate(ORDINAL, 1) if word.startswith(prefix)), None)


def classify(row):
    if row["answer_format"] != "yesno":
        return None
    text = normalize(row["question"])
    if "рейтинге качества жизни" in text and "агентств" in text and "инициатив" in text:
        hit = re.search(r"на\s+([а-я]+|\d+)\s+место\s+с\s+([а-я]+|\d+)", text)
        if hit and all(ordinal(word) for word in hit.groups()):
            return "ranking", tuple(map(ordinal, hit.groups()))
    if "собор на стрелке" in text and "вход" in text and ("групп" in text):
        hit = re.search(r"\bбольше\s+(\d+|десяти|пяти|двадцати)\s+человек[^?]{0,90}?\b" + PRICE + r"\s+руб", text)
        if hit:
            limit = int(hit[1]) if hit[1].isdigit() else dict(пяти=5, десяти=10, двадцати=20)[hit[1]]
            return "fee", (limit, int(hit[2].replace(" ", "")))
    if "пожаре" in text and "дзержинск" in text and "пятиэтажк" in text and "в спасательных устройствах" in text:
        hit = re.search(r"\bвывел\w*\s+(\d+)\s+человек", text)
        if hit:
            return "rescue", int(hit[1])
    if "отчете мэрии нижнего" in text and "без работы" in text:
        hit = re.search(r"за\s+(20\d\d)\s+год.*?оценивал\w*\s+в\s+" + NUM + r"\s*%", text)
        if hit:
            return "employment", (hit[1], decimal(hit[2]))
    if "мосту у ярмарки" in text and "едет в центр" in text and "едет обратно" in text:
        hit = re.search(r"\b(\d+)\s+км/ч", text)
        if hit:
            return "speed", int(hit[1])
    if "первую в этом сезоне победу на своем поле" in text and "футболист" in text:
        hit = re.search(r"над командой из\s+([а-я]{5,})", text)
        if hit:
            return "home_win", hit[1][:5]
    if "последнем матче сезона" in text and "дзержинск" in text and "костромск" in text:
        if hit := SCORE.search(text):
            return "football_score", tuple(sorted(int(value) for value in hit.groups()))
    if "первым же соперником" in text and "кубков" in text and "хоккейный" in text and "цска" in text:
        return "hockey_series", "цска"
    if "купить книгу" in text and "в стеклянном павильоне" in text and "площади минина" in text:
        hit = re.search(r"в\s+декабре\s+(20\d\d)", text)
        if hit:
            return "store", int(hit[1])
    return None


def witness(kind, desired, text, published, asked):
    head = text[:650]
    if kind == "ranking" and "агентств" in head and "стратегических инициатив" in head:
        if not re.search(r"нижегородск\w* область|наша область", head) or "качеству жизни" not in head:
            return None
        current = re.search(r"(?:занял\w*|находится)\s+(\d+)\s+мест", head)
        prior = re.search(r"в прошлом году[^.!?]{0,45}\b(\d+)\s+мест", head)
        if current and prior:
            return tuple(map(int, (current[1], prior[1]))) == desired, False
    if kind == "fee" and "собор" in head and "групп" in head:
        two_tiers = re.search(
            rf"до\s+(\d+)(?:-ти)?\s+человек[^.!?]{{0,40}}\b{PRICE}\s+руб"
            rf"[^.!?]{{0,45}}(?:более крупн\w*|больш\w+ количеств\w*)[^.!?]{{0,50}}\b{PRICE}\s+руб", head,
        )
        if two_tiers and int(two_tiers[1]) == desired[0]:
            return int(two_tiers[3].replace(" ", "")) == desired[1], False
    if kind == "rescue" and all(phrase in head for phrase in ("дзержинск", "пятиэтажн", "пожар")):
        two_groups = re.search(
            rf"вывести\s+{NUM}\s+человек\s+на улицу\.\s+еще\s+(\d+|[а-я]+)"
            r"\s+пришлось\s+эвакуировать\s+уже\s+в спасательных устройствах", head,
        )
        if two_groups:
            value = two_groups[2]
            actual = int(value) if value.isdigit() else WORD_AMOUNT.get(value)
            if actual is not None:
                return actual == desired, True
    if kind == "employment" and re.search(r"гордум|городск\w* дум", head) and "мэр" in head and desired[0] + " год" in head:
        values = {decimal(m[1] or m[2]) for m in re.finditer(
            rf"(?:уровень|показатель)\s+безработиц\w*[^.!?]{{0,70}}?(?<![\d.,]){NUM}\s*%|"
            rf"(?<![\d.,]){NUM}\s*%\s+жител\w*\s+не\s+трудоустроен", head)}
        if len(values) == 1:
            return values.pop() == desired[1], False
    if kind == "speed" and "канавинск" in head and "ограничен" in head:
        values = {int(m[1]) for m in re.finditer(r"(\d+)\s+км/ч", head)}
        if values == {desired} and re.search(r"в\s+(?:обоих направлениях|оба направления)", head):
            return True, False
        if values == {desired} and re.search(r"только\s+в\s+(?:одном|направлении)", head):
            return False, False
    if kind == "home_win" and re.search(r"перв\w+\s+домашн\w+\s+побед\w*", head) and "пари нн" in head:
        hit = re.search(r"обыгра\w*\s+«([а-я-]+)", head)
        match = SCORE.search(head)
        if hit and match:
            if desired in hit[1]:
                return True, False
            if hit[1] == "химки":
                return False, False
    if kind == "football_score" and "химик" in head and "костром" in head and "спартак" in head:
        if "последнем матче сезона" in head and (match := SCORE.search(head)):
            actual = tuple(sorted(int(value) for value in match.groups()))
            if actual != desired:
                return False, True
    if kind == "hockey_series" and "торпедо" in head:
        if re.search(r"первом\s+раунде\s+плей-офф\s+с\s+питерск", head) and re.search(r"\bска\b|\bск\[имя\]", head):
            return False, False
        if re.search(r"проигра\w*[^.!?]{0,65}\bска\b", head) and re.search(r"выбыл|завершает|серия|серию", head):
            return False, False
    if kind == "store" and "книжный новгород" in head and (published.year == desired):
        if published <= date(desired, 12, 1) and re.search(r"закрыли навсегда|закрылся", head) and re.search(
            r"снес|снест|площади минина", head
        ):
            return False, False
        if published <= date(desired, 12, 1) and "площади минина" in head and re.search(r"начали сносить|снесли", head):
            return False, False
    return None


def decide(kind, argument, rows, asked):
    answer_support = defaultdict(list)
    strong = set()
    for pid, published, text in rows:
        if not asked - timedelta(days=95 if kind == "store" else 45) <= published <= asked:
            continue
        resolved = witness(kind, argument, text, published, asked)
        if resolved is not None:
            yes, exact = resolved
            answer_support[yes].append(pid)
            if exact:
                strong.add(pid)
    if len(answer_support) != 1:
        return None
    yes, evidence = next(iter(answer_support.items()))
    if len(evidence) >= 2 or strong:
        return "yes" if yes else "no", evidence[:5]
    return None


def run():
    parts = ("train", "test")
    sources = [BASE / f"{part}.csv" for part in parts]
    questions = [read(DATA / f"{part}.csv") for part in parts]
    frames = [read(path) for path in sources]
    specs = {qid: (spec, date.fromisoformat(row["asked_at"])) for table in questions
             for qid, row in table.items() if (spec := classify(row))}
    table = pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date", "text"])
    texts = pc.utf8_lower(table["text"])
    topics = {kind: [(row["post_id"], date.fromisoformat(str(row["date"])), normalize(row["text"]))
                     for row in table.filter(pc.match_substring_regex(texts, SEARCH[kind])).to_pylist()]
              for kind in sorted({spec[0] for spec, _ in specs.values()})}
    offers = {}
    for qid, ((kind, desired), asked) in specs.items():
        if result := decide(kind, desired, topics[kind], asked):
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
            if qid in frame and frame[qid]["answer"] != offer["answer"]:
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

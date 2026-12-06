"""Verify choice comparisons using reported amounts for each subject."""

from collections import defaultdict
from fractions import Fraction
import csv
import json
import re

import pyarrow.parquet as pq

from check_first_report import DATA, HERE, digest, read
from replay_against_latest import run as replay

BASE = HERE / "status-returned-object/latest"
OUT = HERE / "choice-reported-amounts"
RETRIEVERS = (
    (HERE / "local-window-retrieval/local-window-retrieval/ranks.json", "whole"),
    (HERE / "contrastive-background/contrastive-background/ranks.json", "selected"),
)
NUMBER = r"([1-9]\d{0,2}(?:[ \xa0]\d{3})+|[1-9]\d*)"
CAPACITY = re.compile(
    rf"(?:школ\w*\s+на|рассчитан\w*\s+на)\s+{NUMBER}\s+(?:ученик\w*|мест\b|ребят\w*|детей)"
)
MINIMUM = re.compile(rf"(?:не менее|минимум)\s+{NUMBER}\s+руб\w*\.?\s+(?:в|за)\s+сутки")
RATIO = re.compile(rf"\bс\s+{NUMBER}\s+до\s+{NUMBER}")
YEAR_PAIR = re.compile(rf"в прошлом году (.+?)\s+{NUMBER}\s+человек.{1,12}в этом году .+?\s+{NUMBER}\s+человек")
FACTORS = dict(zip("два три четыре пять шесть семь восемь девять десять".split(), range(2, 11)))
SCHOOL_ID = re.compile(r"школ\w*\s*(?:[-—–]\s*)?№\s*(\d+)")
VILLAGE = re.compile(r"в деревне\s+([а-я]{5,})")
TIE = re.compile(r"одинаков|поровну")
LABEL = re.compile(r"^\s*[abcd]\s*[.)]\s*", re.I)


def normalize(text):
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def integer(text):
    return int(re.sub(r"\s", "", text))


def parse(question):
    text = normalize(question["question"])
    split = re.fullmatch(r"(.+?)\s+[-—–]\s+(.+?)\s+или\s+(.+)\?", text)
    if not split:
        return None
    premise, left, right = split.groups()
    options = dict(zip("abcd", (normalize(LABEL.sub("", x)) for x in json.loads(question["options"]))))
    if "большее число раз" in premise and "по сравнению" in premise:
        kind = "ratio"
        names = [re.fullmatch(r"по\s+([а-я]{5,})", side) for side in (left, right)]
        if not all(names):
            return None
        terms = [m[1][:5] for m in names]
    elif all(word in premise for word in ("минимальн", "туристическ", "налог", "выше")):
        kind = "tax"
        names = [re.match(r"в\s+([а-я]{6,})", side) for side in (left, right)]
        if not all(names):
            return None
        terms = [m[1][:6] for m in names]
    elif all(word in premise for word in ("школа рассчитана", "ученик", "большее")):
        kind = "school"
        district = re.search(r"в\s+([а-я]{6,})\s+районе", left)
        if not district or "действующ" not in left or "крупн" not in left or "запланирован" not in right:
            return None
        terms = [district[1][:6], "мини-город"]
    else:
        return None
    labels = []
    for token in terms:
        matches = [label for label, option in options.items()
                   if token in option and not re.search(r"\b(?:нет|не)\b", option)]
        if len(matches) != 1:
            return None
        labels.extend(matches)
    if labels[0] == labels[1]:
        return None
    equal = [label for label, option in options.items() if TIE.search(option)]
    if kind == "school":
        locality = re.search(r"под\s+([а-я]{6,})", right)
        if not locality:
            return None
        terms.append(locality[1][:6])
    return kind, terms, (*labels, equal[0] if len(equal) == 1 else None)


def school_ids(documents, district):
    ids = set()
    for _, _, text in documents:
        for match in SCHOOL_ID.finditer(text):
            following = text[match.end():match.end() + 75]
            if re.match(r"\s*[-—–]\s*крупнейш", following) and re.search(
                rf"№\s*{match[1]}\s+в\s+{district}", text
            ):
                ids.add(match[1])
    return ids


def school_values(text, position, terms, ids, villages):
    if position == 0:
        if len(ids) != 1:
            return set()
        return {integer(amount[1]) for school in SCHOOL_ID.finditer(text)
                if school[1] in ids for amount in CAPACITY.finditer(text, school.end(), school.end() + 105)
                if not re.search(r"\.\s+школ\w*|школ\w*\s*№", text[school.end():amount.start()])}
    if terms[1] not in text[:360] or not villages & set(VILLAGE.findall(text[:360])):
        return set()
    return {integer(amount[1]) for amount in CAPACITY.finditer(text)
            if re.search(r"постро|возвед|планиру", text[max(0, amount.start() - 70):amount.end()])}


def ratio_values(text, subject, rival):
    values = set()
    for clause in re.split(r"[.!?]|,\s+а\s+", text):
        if subject not in clause or rival in clause:
            continue
        for match in RATIO.finditer(clause):
            before, after = integer(match[1]), integer(match[2])
            if clause.index(subject) < match.start():
                values.add(Fraction(after, before))
        pair = YEAR_PAIR.search(clause)
        if pair and subject in pair[1]:
            values.add(Fraction(integer(pair[3]), integer(pair[2])))
        factor = re.search(r"увеличил\w*\s+в\s+([а-я]+)\s+раз\b", clause)
        if factor and factor[1] in FACTORS and clause.index(subject) < factor.start():
            values.add(Fraction(FACTORS[factor[1]]))
    return values


def extract(spec, documents):
    kind, terms, labels = spec
    ids = school_ids(documents, terms[0]) if kind == "school" else set()
    villages = {village for _, title, text in documents if kind == "school" and terms[2] in title
                and terms[1] in text[:360] for village in VILLAGE.findall(text[:360])}
    votes = [defaultdict(list), defaultdict(list)]
    for pid, title, text in documents:
        for position, term in enumerate(terms[:2]):
            if kind == "school":
                values = school_values(text, position, terms, ids, villages)
            elif kind == "ratio":
                if "егэ" not in text or not re.search(r"стобалль|100-балль|сто балл", text):
                    continue
                values = ratio_values(text, term, terms[1 - position])
            else:
                if term not in title or "туристическ" not in title or terms[1 - position] in title:
                    continue
                values = {integer(m[1]) for m in MINIMUM.finditer(text)}
            if len(values) == 1:
                votes[position][values.pop()].append(pid)
    if any(len(side) != 1 for side in votes):
        return None
    (left, a), (right, b) = (next(iter(side.items())) for side in votes)
    if kind == "ratio" and min(left, right) <= 1:
        return None
    if len(set(a + b)) < 2:
        return None
    answer = labels[0 if left > right else 1 if left < right else 2]
    if answer is None:
        return None
    return answer, [str(left), str(right)], list(dict.fromkeys([a[0], b[0], *a[1:], *b[1:]]))


def run():
    ranks = [(json.loads(path.read_bytes()), mode) for path, mode in RETRIEVERS]
    questions = [read(DATA / f"{part}.csv") for part in ("train", "test")]
    specs = {qid: (spec, row["asked_at"]) for part in questions for qid, row in part.items()
             if row["answer_format"] == "choice" and (spec := parse(row))}
    ids = {int(pid) for qid in specs for rank, mode in ranks for pid in rank[qid][mode][:24]}
    table = pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date", "text"],
                          filters=[("post_id", "in", sorted(ids))])
    docs = {row["post_id"]: (str(row["date"]), normalize(row["text"].split("\n", 1)[0])[:115],
                            normalize(row["text"])) for row in table.to_pylist()}
    offers = {}
    for qid, (spec, asked) in specs.items():
        results = []
        for rank, mode in ranks:
            documents = [(pid, *docs[pid][1:]) for pid in rank[qid][mode][:24] if docs[pid][0] <= asked]
            results.append(extract(spec, documents))
        if all(results) and results[0][:2] == results[1][:2]:
            answer, values, evidence = results[0]
            offers[qid] = dict(answer=answer, values=values,
                               evidence=list(dict.fromkeys(evidence + results[1][2]))[:5])
    OUT.mkdir(exist_ok=True)
    audit = dict(ranks={str(path): digest(path) for path, _ in RETRIEVERS},
                 matched=len(specs), offers=offers)
    (OUT / "offers.json").write_text(json.dumps(audit, indent=2) + "\n")
    sources, proposals = [], []
    for part in ("train", "test"):
        source = BASE / f"{part}.csv"
        rows = read(source)
        for qid, offer in offers.items():
            if qid in rows and rows[qid]["answer"] != offer["answer"]:
                rows[qid]["answer"] = offer["answer"]
                rows[qid]["evidence"] = " ".join(map(str, offer["evidence"]))
        path = OUT / f"source-{part}.csv"
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, ["qid", "answer", "evidence"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows.values())
        sources.append(source)
        proposals.append(path)
    replay(sources, sources, proposals, OUT / "latest")


if __name__ == "__main__":
    run()

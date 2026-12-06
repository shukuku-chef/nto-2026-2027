"""Reorder existing citations only when a source directly states the requested count."""

from collections import Counter
import csv
from decimal import Decimal
import json
import re
import sys

import pyarrow.parquet as pq

from check_first_report import DATA, HERE, digest, read
from replay_against_latest import run as replay

BASE = HERE / "number-explicit-quantities/with-physical-totals"
OUT = HERE / "citation-direct-counts"
RANKS = (
    (HERE / "local-window-retrieval/local-window-retrieval/ranks.json", "whole"),
    (HERE / "contrastive-background/contrastive-background/ranks.json", "selected"),
)
NUMBER = r"(?<![\w\d.,])(\d{1,3}(?:[ \xa0]\d{3})+|\d+(?:[,.]\d+)?)"
SKIP = re.compile(r"насколько|на сколько|разниц\w*|суммарно|вместе|по сравнению|отношени\w*|между|"
                  r"в среднем|против|в обоих|в совокупности|больше|меньше|прибав\w*|выч\w*")
UNITS = {
    "человек": r"человек\w*|людей",
    "зрителей": r"зрител\w*|болельщик\w*",
    "мест": r"мест\b|машиномест\w*|парковочн\w+\s+мест\w*",
    "место": r"мест\w*|машиномест\w*",
    "домов": r"дом\w*|многоквартирн\w+\s+дом\w*",
    "квартир": r"квартир\w*",
    "автобусов": r"автобус\w*",
    "участников": r"участник\w*",
    "адресов": r"адрес\w*",
    "детей": r"детей|реб[ея]\w*",
    "вагонов": r"вагон\w*",
    "школ": r"школ\w*",
    "детёнышей": r"детеныш\w*",
    "пассажиров": r"пассажир\w*",
    "цветов": r"цвет\w*",
}
NOISE = set("скольк всего котор каков какой больш меньш нижни нижне нижег город получ этот нашей наше около почти тысяч после прошл нынеш вмест имени будут будет стало нужно также через самых номер своег отчет насчи оказа лишь начал наход район округ жител челов".split())
UNIT_RX = {name: re.compile(rf"{NUMBER}\s+(?:{forms})\b") for name, forms in UNITS.items()}
SENTENCES = re.compile(r"(?<=[.!?…])\s+|\n+")
TOKENS = re.compile(r"[а-я]{5,}")
SNOW = re.compile(r"\bдо\s+(\d+(?:[,.]\d+)?)\s+мм\s+осадков")
RECORD = re.compile(r"рекорд\w*|сам\w+ сильн\w+|\d+ лет наблюдени")
FINAL = re.compile(r"финальн\w+\s+(?:встреч\w*|поедин\w*|матч\w*)[^.!?]{0,135}с[чь]ет\w*\s+(\d+)\s*[:–-]\s*(\d+)")


def normalize(text):
    return text.lower().replace("ё", "е")


def terms(text):
    return {word[:5] for word in TOKENS.findall(text)} - NOISE


def decimal(text):
    return Decimal(re.sub(r"\s", "", text).replace(",", "."))


def fragments(text):
    sentences = [sentence for sentence in SENTENCES.split(normalize(text)) if sentence.strip()]
    for i, sentence in enumerate(sentences):
        yield sentence
        if i and len(sentence) + len(sentences[i - 1]) <= 450:
            yield sentences[i - 1] + " " + sentence


def proof_score(question_terms, answer, rule, text):
    best = None
    for fragment in fragments(text):
        for match in rule.finditer(fragment):
            if decimal(match[1]) != answer:
                continue
            start = max(0, match.start() - 115)
            end = min(len(fragment), match.end() + 85)
            overlap = question_terms & terms(fragment[start:end])
            if best is None or len(overlap) > len(best):
                best = overlap
    return best


def select(view, matches, counts):
    def strength(pid):
        return sum(1 / counts[token] for token in matches[pid]), len(matches[pid])

    candidates = [pid for pid in view if pid in matches and len(matches[pid]) >= 2]
    if candidates:
        return max(candidates, key=strength)
    return None


def explicit_case(row, answer):
    question = normalize(row["question"])
    if row["answer_format"] == "number" and "партий" == row["unit"] and answer.isdecimal() \
            and re.search(r"финал|решающ", question) and re.search(r"теннис|ракеткой у стола", question):
        return "sets", int(answer)
    if row["answer_format"] == "yesno" and answer == "no" and "январ" in question and "рекорд" in question:
        bound = re.search(r"\bдо\s+(\d+)\s+миллиметр\w*\s+снег", question)
        if bound:
            return "snow", int(bound[1])
    return None


def explicit_proof(mode, value, text, published, asked):
    text = normalize(text)
    if mode == "sets":
        if "настольному теннису" not in text or "чемпионат россии" not in text or "нижегородк" not in text:
            return None
        scores = {(int(m[1]), int(m[2])) for m in FINAL.finditer(text)}
        if len(scores) != 1:
            return None
        first, second = scores.pop()
        return value if first + second == value else None
    if published[:7] != asked[:4] + "-01" or not RECORD.search(text) or not re.search(r"снегопад|метел", text):
        return None
    amounts = {decimal(m[1]) for m in SNOW.finditer(text)}
    if len(amounts) == 1 and (amount := amounts.pop()) < value:
        return str(amount)
    return None


def recommend_explicit(spec, docs, left, right, old):
    asked, mode, value = spec
    evidence = {}
    for pid in dict.fromkeys(left + right):
        published, text = docs[pid]
        if published <= asked:
            proof = explicit_proof(mode, value, text, published, asked)
            if proof is not None:
                evidence[pid] = proof
    shared = [pid for pid in left if pid in right and pid in evidence]
    if mode == "snow" and (len(shared) < 2 or len(set(evidence.values())) != 1):
        return None
    if shared and not set(shared).issubset(old):
        return dict(evidence=list(dict.fromkeys([*shared, *old]))[:5],
                    proof=mode, checked_values=sorted({evidence[pid] for pid in shared}))
    return None


def run(explicit=False):
    ranks = [(json.loads(path.read_bytes()), mode) for path, mode in RANKS]
    sources = [BASE / f"{part}.csv" for part in ("train", "test")]
    frames = [read(path) for path in sources]
    parts = [read(DATA / f"{part}.csv") for part in ("train", "test")]
    specs = {}
    for part, frame in zip(parts, frames):
        for qid, row in part.items():
            wording = normalize(row["question"])
            answer = frame[qid]["answer"]
            if explicit:
                if spec := explicit_case(row, answer):
                    specs[qid] = row["asked_at"], *spec
                continue
            if row["answer_format"] != "number" or row["unit"] not in UNIT_RX or SKIP.search(wording):
                continue
            if re.fullmatch(r"\d+(?:[,.]\d+)?", answer):
                specs[qid] = row["asked_at"], decimal(answer), UNIT_RX[row["unit"]], terms(wording)
    ids_by_question = {
        qid: [rank[qid][mode][:(32 if explicit else 24)] for rank, mode in ranks] +
        [[int(pid) for pid in frame[qid]["evidence"].split()]]
        for frame in frames for qid in frame.keys() & specs.keys()
    }
    ids = {int(pid) for views in ids_by_question.values() for view in views for pid in view}
    docs = {row["post_id"]: (str(row["date"]), row["text"])
            for row in pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date", "text"],
                                     filters=[("post_id", "in", sorted(ids))]).to_pylist()}
    offers = {}
    for qid, spec in specs.items():
        left, right, old = ids_by_question[qid]
        if explicit:
            if offer := recommend_explicit(spec, docs, left, right, old):
                offers[qid] = offer
            continue
        asked, answer, rule, target = spec
        all_ids = set(left + right + old)
        matches = {}
        counts = Counter()
        for pid in all_ids:
            published, text = docs[pid]
            if published > asked:
                continue
            counts.update(terms(normalize(text)))
            if (hit := proof_score(target, answer, rule, text)) is not None:
                matches[pid] = hit
        a = select(left, matches, counts)
        b = select(right, matches, counts)
        if a is None or b != a or (old and a == old[0]):
            continue
        if not old or len(matches[a]) > len(matches.get(old[0], set())):
            offers[qid] = dict(evidence=list(dict.fromkeys([a, *old]))[:5],
                               distinct_terms=sorted(matches[a]),
                               prior_terms=sorted(matches.get(old[0], set())) if old else [])
    output = OUT / "explicit" if explicit else OUT
    output.mkdir(exist_ok=True, parents=True)
    audit = dict(ranks={str(path.relative_to(HERE)): digest(path) for path, _ in RANKS},
                 matched={p: sum(qid in specs for qid in questions) for p, questions in zip(("train", "test"), parts)},
                 offers=offers)
    (output / "offers.json").write_text(json.dumps(audit, indent=2) + "\n")
    proposals = []
    for part, frame in zip(("train", "test"), frames):
        for qid in frame.keys() & offers.keys():
            frame[qid]["evidence"] = " ".join(map(str, offers[qid]["evidence"]))
        path = output / f"source-{part}.csv"
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, ["qid", "answer", "evidence"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(frame.values())
        proposals.append(path)
    replay(sources, sources, proposals, output / "latest")


if __name__ == "__main__":
    run("--explicit" in sys.argv)

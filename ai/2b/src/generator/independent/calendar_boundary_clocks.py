"""Use the clock requested for each boundary of a day interval."""

from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
import json
from math import log, sqrt
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from nltk.stem.snowball import RussianStemmer

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/calendar-boundary-conditions")
UNIT = re.compile(r"\b(?:день|дня|дней|дни|сутк\w*|дн)\b")
REPORT = re.compile(r"^\s*(?:(?:перв\w*|последн\w*|ранн\w*|исходн\w*)\s+)?"
                    r"(?:новост\w*|сообщени\w*|публикаци\w*|объявлени\w*|обещани\w*|анонс\w*)\b")
FIRST = re.compile(r"^\s*перв\w*\b")
BETWEEN = re.compile(r"\bмежду\s+(?P<first>.+?)\s+и\s+(?P<last>(?:перв\w*\s+)?(?:новост|сообщени|публикаци|объявлени)\w*.+)")
FROM = re.compile(r"\b(?:от|с момента|со дня)\s+(?P<first>.+?)\s+до\s+"
                  r"(?P<last>(?:(?:того\s+)?(?:дня|момента)|(?:перв\w*\s+)?"
                  r"(?:новост\w*|сообщени\w*|публикаци\w*|объявлени\w*|"
                  r"прилет\w*|запуск\w*|открыти\w*|прибыт\w*))\b.+)")
LATER = re.compile(r"\bпозже\s+первоначальн\w*\s+объявленн\w*\s+дат\w*"
                   r"(?P<first>.+?)\b(?:на самом деле|фактически)\b(?P<last>.+)")
REPORTED_DAY = re.compile(r"\b(?:объявил\w*|сообщил\w*|стало\s+известно|назвали|опубликовал\w*)\b")
HAPPENED = re.compile(
    r"\b(?:состоя(?:лся|лась|лось|лись)|прош(?:ел|ла|ло|ли)|приземли\w*|встретил\w*|"
    r"прибыл\w*|открыл(?:ся|ась|ось|ись)|открыли|заработал\w*|запустил\w*|"
    r"стал[аио]?\s+платн\w*|начал\w*|завершил\w*|закрыл(?:ся|ась|ось|ись)|"
    r"выбрали|назвали|объявил\w*|рассказал\w*)\b"
)
PLAN = re.compile(r"\b(?:запланир\w*|планиру\w*|обещал\w*|назнач\w*|запуск|буд(?:ет|ут)|"
                  r"стан(?:ет|ут)|откро\w*(?:ет|ют|ется|ются)|закро\w*(?:ет|ют|ется|ются)|"
                  r"пройдет|начн\w*(?:ет|ут)|сдела(?:ют|ет))\b")
UNCERTAIN = re.compile(r"\b(?:если|может|могут|предлагают|не)\s+(?:\w+\s+){0,2}$")
RELATIVE = re.compile(r"\b(?:сегодняшн\w*\s+(?:дня|дне)|сегодня|вчера|накануне)\b")
HALF = re.compile(r"\b(?:наполовину|половин\w*|50\s*%)\b")
PERCENT = re.compile(r"\b(\d{1,3})(?:[,.]\d+)?\s*%")
MORE = re.compile(r"\b(?:более|свыше|больше)\s+(?:чем\s+)?(\d{1,4}|двухсот|трехсот|четырехсот|пятисот|сотни)\b")
WRITTEN = {"двухсот": 200, "трехсот": 300, "четырехсот": 400, "пятисот": 500, "сотни": 100}
NUMBER = re.compile(r"(?<![\d.,])(\d{2,4})(?![\d.,])")
WORD = re.compile(r"[а-яa-z]{3,}")
SENTENCE = re.compile(r"(?<=[.!?…])\s+|\n+")
STOP = set(
    "сколько прошло дней день того когда от того между чтобы назад после новостью "
    "сообщение сообщили сообщил объявили публикации первой первое начала нашей вчера "
    "первого уже там этой этот тот этого какие самую самом деле фактически сказать "
    "сегодня более ответ число них потому далее наполовину половины".split()
)
STEM = RussianStemmer().stem
GENERIC = {STEM(word) for word in (
    "новость", "сообщение", "объявление", "обещание", "запуск", "еще", "условия", "выполнен",
    "день", "тогда", "двухсот", "трехсот", "будущий", "ранее", "впервые", "область",
)}
FORECAST = re.compile(r"\b(?:будущ\w*|план\w*|обеща\w*)\b")
NAMED_CHANGE = re.compile(r"\b(?:имя|названи\w*)\b.+\b(?:стало\s+известно|назвали|выбрали)\b")
DETAILS = re.compile(r"\bуслови\w*\s+(?:(?:ее|его|их|для)\s+)?"
                     r"(?:получени\w*|участи\w*|выдач\w*|предоставлени\w*)\b")
ELIGIBILITY = re.compile(r"\b(?:чтобы\s+получить|при\s+соблюдении(?:\s+ряда)?\s+услови\w*|"
                         r"могут\s+рассчитывать|право\s+на\s+(?:получени\w*|выплат\w*))\b")
NAMED_RESULT = re.compile(r"\b(?:выбрал\w*|предложил\w*|получил\w*|назвал\w*|перед вами|победил\w*)\b")
SYNONYMS = tuple((label, re.compile(pattern)) for label, pattern in (
    ("парковк", r"^(?:стоянк|парковк)"),
    ("плат", r"^(?:платн|оплат|плат$)"),
    ("прибыт", r"^(?:прилет|приземл|прибыл|прибыт)"),
    ("рейс", r"^(?:авиарейс|рейс|самолет)"),
    ("соревнован", r"^(?:гонк|соревнован|турнир)"),
    ("лед", r"^(?:льд|лед|ледов|ледян)"),
))


@dataclass(frozen=True)
class Boundary:
    text: str
    clock: str
    earliest: bool

    @property
    def terms(self):
        return topic(self.text)


def normalize(text):
    return text.lower().replace("ё", "е").replace("wi‑fi", "wi-fi")


def topic(text):
    stems = {STEM(word) for word in WORD.findall(text) if word not in STOP}
    return {next((label for label, synonym in SYNONYMS if synonym.search(word)), word) for word in stems}


def split_question(question):
    clean = re.split(r"\b(?:ответ|ответьте)\s*[-–—:]", normalize(question))[0].strip(" ?.\n")
    for pattern in (BETWEEN, FROM, LATER):
        hit = pattern.search(clean)
        if hit is None:
            continue
        left, right = hit["first"], hit["last"]
        if pattern == LATER:
            return Boundary(left, "planned", True), Boundary(left + " " + right, "happened", True)
        if not REPORT.match(left):
            continue
        clock = "published" if REPORT.match(right) or REPORTED_DAY.search(right) else "happened"
        return Boundary(left, "published", bool(FIRST.match(left))), Boundary(right, clock, True)
    return ()


def exact_numbers(text):
    return {int(n) for n in NUMBER.findall(text) if not 1900 <= int(n) <= 2100}


def anchors(boundary, text):
    query = boundary.text
    if HALF.search(query):
        return bool(HALF.search(text) or any(48 <= int(n) <= 52 for n in PERCENT.findall(text)))
    threshold = MORE.search(query)
    if threshold:
        value = WRITTEN.get(threshold[1], int(threshold[1]) if threshold[1].isdigit() else 0)
        return bool(MORE.search(text) or any(value < n <= 1.5 * value for n in exact_numbers(text)))
    exact = exact_numbers(query)
    return not exact or bool(exact & exact_numbers(text))


def snippets(article):
    lines = [p for p in SENTENCE.split(article) if p.strip()]
    return [(line[:450], " ".join(lines[max(0, i - 1):i + 2])[:790]) for i, line in enumerate(lines)]


def assertions(line, pattern):
    return (hit for hit in pattern.finditer(line)
            if not UNCERTAIN.search(line[max(0, hit.start() - 42):hit.start()]))


def extract_clock(line, nearby, published, boundary, parse_dates):
    if boundary.clock == "published":
        return [(published, 0.0)]
    mentions = list(parse_dates(line, published))
    if boundary.clock == "planned":
        if not any(assertions(line, PLAN)) and not any(assertions(nearby, PLAN)):
            return []
        return [(day, 0.05) for day, _, kind in mentions
                if kind in (1, 2, 3) and published <= day <= published + timedelta(days=366)]
    marks = list(assertions(line, HAPPENED))
    if not marks:
        return []
    relatives = [hit for hit in RELATIVE.finditer(line)
                 if min(abs(hit.start() - mark.start()) for mark in marks) <= 105]
    if relatives:
        return [(published - timedelta(days=int("вчера" in hit[0] or "накануне" in hit[0])), 0.13)
                for hit in relatives]
    matching = [(day, 0.08) for day, point, kind in mentions if kind in (1, 2, 3)
                and date.min < day <= published and (published - day).days <= 35
                and min(abs(mark.start() - point) for mark in marks) <= 69]
    return matching or [(published, 0.0)]


def weights_for(query, source_words):
    frequencies = Counter(w for words in source_words.values() for w in words & query)
    return {word: 1 + log((len(source_words) + 1) / (frequencies[word] + 1)) for word in sorted(query)}


def contextual_terms(boundary, other, articles):
    direct = boundary.terms - GENERIC
    inherited = other.terms - direct - GENERIC
    if not direct:
        direct = boundary.terms
    inherited = {
        word for word in inherited
        if sum(word in terms for terms in articles.values()) >= 2
    }
    return weights_for(direct, articles), weights_for(inherited, articles)


def linked_anchors(boundary, nearby):
    if not anchors(boundary, nearby):
        return False
    if boundary.clock == "published" and FORECAST.search(boundary.text) and not PLAN.search(nearby):
        return False
    return not NAMED_CHANGE.search(boundary.text) or bool(NAMED_RESULT.search(nearby))


def linked_strength(local, nearby, own, related):
    in_line, in_context = topic(local), topic(nearby)
    direct, context = in_line & own.keys(), in_context & own.keys()
    inheritance = in_context & related.keys()
    if not direct and len(inheritance) < 2:
        return 0.0
    if len(context | inheritance) < 2:
        return 0.0
    if related and len(own) <= 3 and not inheritance:
        return 0.0
    primary = sum(own[w] for w in sorted(direct)) + 0.48 * sum(own[w] for w in sorted(context - direct))
    shared = sum(related[w] for w in sorted(inheritance)) / max(1, sum(related.values()))
    return 0.76 * primary / max(1, sum(own.values())) + 0.24 * shared


def witnesses(boundary, ids, documents, weights, parse_dates, typed, linked=None):
    total = sum(weights.values())
    hits = {}
    for i, pid in enumerate(ids, 1):
        published, pieces = documents[pid]
        for local, nearby in pieces:
            if linked is not None:
                if not linked_anchors(boundary, nearby):
                    continue
                strength = linked_strength(local, nearby, weights, linked)
            else:
                direct, context = topic(local) & weights.keys(), topic(nearby) & weights.keys()
                if not direct or len(context) < min(2, len(weights)):
                    continue
                if typed and not anchors(boundary, nearby):
                    continue
                strength = (sum(weights[w] for w in sorted(direct))
                            + 0.43 * sum(weights[w] for w in sorted(context - direct))) / total
            if strength < 0.16:
                continue
            days = extract_clock(local, nearby, published, boundary, parse_dates) if typed else [(published, 0.0)]
            for day, bonus in days:
                quality = strength + bonus + 0.055 / sqrt(i)
                hits[(day, pid)] = max(hits.get((day, pid), 0.0), quality)
    if not hits:
        return []
    best = max(hits.values())
    rows = [(day, pid, round(quality, 7)) for (day, pid), quality in hits.items() if quality >= best - 0.10]
    return sorted(rows, key=lambda x: (x[0], -x[2], x[1]) if boundary.earliest else (-x[2], x[0], x[1]))[:8]


def pair(start, end):
    return next(((a, b) for a in start for b in end if a[0] < b[0] and a[1] != b[1]), None)


def select(events, sources, docs, weights, parse_dates, typed):
    a, b = [witnesses(event, sources, docs, weight, parse_dates, typed)
            for event, weight in zip(events, weights, strict=True)]
    return pair(a, b)


def announcement_dates(boundary, view, docs, weights, related, near):
    hits = {}
    for pid in view:
        day, snippets = docs[pid]
        if not near - timedelta(days=2) <= day <= near:
            continue
        admissible = [linked_strength(local, text, weights, related) for local, text in snippets
                      if (DETAILS.search(local) or ELIGIBILITY.search(local)) and linked_anchors(boundary, text)]
        if admissible and max(admissible) >= 0.18:
            hits.setdefault(day, []).append((max(admissible), pid))
    return {day: sorted(items, reverse=True) for day, items in hits.items() if len(items) >= 2}


def select_linked(events, sources, docs, articles, parse_dates):
    weights = [contextual_terms(event, other, articles)
               for event, other in zip(events, events[::-1], strict=True)]
    left, right = [witnesses(event, sources, docs, own, parse_dates, True, linked)
                   for event, (own, linked) in zip(events, weights, strict=True)]
    return pair(left, right)


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def ranking(folder, checksum):
    file = next(p for p in INPUT.rglob("ranks.json") if p.parent.name == folder)
    data = file.read_bytes()
    assert sha256(data).hexdigest() == json.loads(file.with_name("metrics.json").read_bytes())[checksum]
    return json.loads(data)


def grouped_ci(old, new, groups):
    frame = pd.DataFrame(
        [(groups.at[k], row["w"], row["w"] * (new[k]["s"] - row["s"]))
         for k, row in old.items()], columns=["group", "weight", "gain"]
    ).groupby("group").sum().to_numpy()
    samples = np.random.default_rng(42).integers(len(frame), size=(4000, len(frame)))
    weight, gain = frame[samples].sum(axis=1).T
    return np.quantile(100 * gain / weight, [0.025, 0.975]).tolist()


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    story = next(INPUT.rglob("independent-story-ranks.json")).parent
    quantities = next(INPUT.rglob("quantities.py")).parent
    sys.path[:0] = [str(data), str(quantities)]
    from quantities import dates as parse_dates
    import score
    import submission

    adapted = ranking("contrastive-retrieval", "sha256")
    background = ranking("local-window-retrieval", "ranks_sha256")
    archive = pd.concat([read(story / f"pool-followup{suffix}.csv") for suffix in ("-oof", "")])
    train, test = [read(data / f"{part}.csv") for part in ("train", "test")]
    groups = read(data / "train_groups.csv")["group"]
    questions = pd.concat([train, test]).drop(columns=["answer", "evidence", "level"])
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"]).set_index("post_id")
    days = posts.date.astype(str).str[:10]
    arms = {name: archive.copy() for name in ("publication-control", "typed", "agreement", "nearby-agreement", "linked-clock", "nearby-linked", "named-result", "conditions-release")}
    candidates = {}
    for row in questions.itertuples():
        k = row.Index
        if row.answer_format != "number" or not UNIT.search(row.unit) or not (events := split_question(row.question)):
            continue
        if not all(event.terms for event in events):
            continue
        incumbent = archive.at[k, "answer"]
        prior = list(map(int, archive.at[k, "evidence"].split()))
        views = [list(dict.fromkeys([*prior, *map(int, ids)]))[:24]
                 for ids in (adapted[k]["adapted"], background[k]["background"])]
        ids = set().union(*views)
        assert all(days.at[pid] <= row.asked_at for pid in ids)
        documents = {pid: (date.fromisoformat(days.at[pid]), normalize(posts.at[pid, "text"])) for pid in ids}
        words = {pid: topic(t) for pid, (_, t) in documents.items()}
        weights = [weights_for(event.terms, words) for event in events]
        docs = {pid: (day, snippets(text)) for pid, (day, text) in documents.items()}
        results = {"publication-control": [select(events, view, docs, weights, parse_dates, False) for view in views],
                   "typed": [select(events, view, docs, weights, parse_dates, True) for view in views]}
        for label, options in results.items():
            ranked = sorted((p for p in options if p and p[1][0].isoformat() <= row.asked_at),
                            key=lambda p: sum(hit[2] for hit in p), reverse=True)
            if ranked:
                a, b = ranked[0]
                new = str((b[0] - a[0]).days)
                evidence = " ".join(map(str, list(dict.fromkeys([a[1], b[1], *prior]))[:5]))
                arms[label].loc[k] = new, evidence
        a, b = results["typed"]
        if a and b and [x[0] for x in a] == [x[0] for x in b] and a[1][0].isoformat() <= row.asked_at:
            if min(hit[2] for hit in (*a, *b)) >= 0.30:
                amount = (a[1][0] - a[0][0]).days
                evidence = " ".join(map(str, list(dict.fromkeys([a[0][1], a[1][1], b[0][1], b[1][1], *prior]))[:5]))
                arms["agreement"].loc[k] = str(amount), evidence
                if incumbent.isdigit() and 0 < abs(int(incumbent) - amount) <= 2:
                    arms["nearby-agreement"].loc[k] = str(amount), evidence
        linked = [select_linked(events, view, docs, words, parse_dates) for view in views]
        results["linked-clock"] = linked
        a, b = linked
        if a and a[1][0].isoformat() <= row.asked_at:
            amount = (a[1][0] - a[0][0]).days
            evidence = " ".join(map(str, list(dict.fromkeys([a[0][1], a[1][1], *prior]))[:5]))
            arms["linked-clock"].loc[k] = str(amount), evidence
            if (b and [x[0] for x in a] == [x[0] for x in b]
                    and min(hit[2] for hit in (*a, *b)) >= 0.22
                    and incumbent.isdigit() and 0 < abs(int(incumbent) - amount) <= 2):
                arms["nearby-linked"].loc[k] = str(amount), evidence
        if a and b and [item[0] for item in a] == [item[0] for item in b]:
            first_date, last_date = [item[0] for item in a]
            elapsed = (last_date - first_date).days
            if (NAMED_CHANGE.search(events[1].text) and min(a[0][2], b[0][2]) >= 0.35
                    and min(a[1][2], b[1][2]) >= 0.15 and incumbent.isdigit()
                    and 0 < abs(int(incumbent) - elapsed) <= 2):
                proof = list(dict.fromkeys([a[0][1], a[1][1], b[0][1], b[1][1], *prior]))[:5]
                arms["named-result"].loc[k] = str(elapsed), " ".join(map(str, proof))
                results["named-result"] = [str(elapsed), proof]
            if (FORECAST.search(events[0].text) and DETAILS.search(events[1].text)
                    and events[1].clock == "published" and elapsed >= 7):
                primary, inherited = contextual_terms(events[1], events[0], words)
                by_view = [announcement_dates(events[1], view, docs, primary, inherited, last_date)
                           for view in views]
                alternatives = sorted(by_view[0].keys() & by_view[1].keys())
                if alternatives:
                    confirmed = alternatives[0]
                    span = (confirmed - first_date).days
                    if incumbent.isdigit() and 0 < abs(int(incumbent) - span) <= 2:
                        support = [item[1] for dated in by_view for item in dated[confirmed][:2]]
                        proof = list(dict.fromkeys([a[0][1], *support, *prior]))[:5]
                        arms["conditions-release"].loc[k] = str(span), " ".join(map(str, proof))
                        results["conditions-release"] = [str(span), proof]
        candidates[k] = dict(clocks=[event.clock for event in events], results=results)

    raw = json.dumps(candidates, sort_keys=True, default=str).encode()
    (OUT / "candidates.json").write_bytes(raw)
    gold = {item["id"]: item for item in score.load_gold([str(data / "train.csv")])}
    report = {"scope": {part: sum(k in sub.index for k in candidates) for part, sub in (("train", train), ("test", test))},
              "candidates_sha256": sha256(raw).hexdigest(), "arms": {}}
    for label, frame in {"archive": archive, **arms}.items():
        files = {}
        for part, original in (("train", train), ("test", test)):
            sub = frame.loc[original.index]
            path = OUT / f"{label}-{part}.csv"
            sub.to_csv(path)
            rows = submission.read_csv(path, ["qid", "answer", "evidence"], exact=True)
            assert not submission.validate_rows(rows, submission.read_csv(data / f"{part}.csv", ["qid", "answer_format"]), set(posts.index))
            assert all(days.at[int(pid)] <= original.at[k, "asked_at"] for k, evidence in sub.evidence.items() for pid in evidence.split())
            if part == "test":
                assert sub.index.equals(read(data / "sample_submission.csv").index)
            files[part] = dict(changed=int(sub.ne(archive.loc[original.index]).any(axis=1).sum()),
                               sha256=sha256(path.read_bytes()).hexdigest())
        rows = {k: score.score_item(item, dict(answer=frame.at[k, "answer"], evidence=frame.at[k, "evidence"].split()))
                for k, item in gold.items()}
        if label == "archive":
            baseline = rows
        report["arms"][label] = dict(score=score.total(list(rows.values())),
                                     scope_score=score.total([rows[k] for k in candidates if k in rows]),
                                     paired_group_ci=grouped_ci(baseline, rows, groups), files=files)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    run()

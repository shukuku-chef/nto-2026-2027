"""Measure the difference between announced, revised, and actual start dates."""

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
OUT = Path("/kaggle/working/calendar-schedule-place-forms")
DAY = re.compile(r"\b(?:день|дня|дней|дни|сутк\w*)\b")
MONTH = re.compile(r"\bмесяц\w*\b")
YEAR = re.compile(r"\b(?:год\w*|лет)\b")
COMPARISON = re.compile(r"\bна\s+сколько\b.+\b(?:позже|раньше|сдвинул\w*|перенес\w*)\b")
REVISED = re.compile(r"\b(?:сдвинул\w*|перенес\w*|решили)\b")
ACTUAL_QUESTION = re.compile(r"\b(?:в\s+итоге|на\s+самом\s+деле|наконец|реально|фактически)\b")
FIRST_QUESTION = re.compile(r"\b(?:самог\w*\s+ранн\w*|перв\w*|первоначальн\w*|обещанн\w*|обещани\w*)\b")
RETRO = re.compile(r"\b(?:изначальн\w*|первоначальн\w*|сначал[ае]|раньше|прежде|"
                   r"планировал\w*|хотел\w*|обещал\w*|должн\w*\s+был\w*)\b")
PLAN = re.compile(r"\b(?:план\w*|буд(?:ет|ут)|собира\w*|состоится|пройдет|"
                  r"откро\w*(?:ет|ют|ется|ются)|закро\w*(?:ет|ют|ется|ются)|"
                  r"запуст\w*(?:ят|ит)|запуск|поед\w*|полет\w*|"
                  r"начн\w*(?:ет|ут|ется|утся)|заверш\w*(?:ат|ит)|перенес\w*|"
                  r"начало|дат[ауе]|срок\w*|стан(?:ет|ут))\b")
DONE = re.compile(r"\b(?:начал(?:ись|ась|ось|ся|и)|стартовал\w*|"
                  r"открыл(?:ся|ась|ось|ись)|открыли|официально\s+открыт\w*|"
                  r"заработал\w*|состоя(?:лся|лась|лось|лись)|"
                  r"запустил\w*|вышл[аои]?|возобнов\w*|прош(?:ел|ла|ло|ли)|"
                  r"стал[аио]?\s+платн\w*|завершен[аои]?|пустил\w*|введен[аои]?)\b")
CONDITIONAL = re.compile(r"\b(?:не|может|могут|если|должны\s+были|планировали|планируется)\s+(?:\w+\s+){0,3}$")
END = re.compile(r"\b(?:по|вплоть\s+до|продлится\s+до|закончится|закончатся)\s*$")
RELATIVE = re.compile(r"\b(?:сегодняшн\w*\s+(?:дня|дне)|сегодня|вчера|вчерашн\w*\s+дня)\b")
CORRECTION = re.compile(r"\bне\s+с\s+(?P<before>[^.!?\n]{2,100}?),\s*"
                        r"(?:как\s+[^.!?\n]{0,60}?,\s*)?а\s+с\s+(?P<after>[^.!?\n]{3,110})")
MONTHS = "январ феврал март апрел ма июн июл август сентябр октябр ноябр декабр".split()
MONTH_WORD = r"(?:январ\w*|феврал\w*|март\w*|апрел\w*|ма[йяе]|июн\w*|июл\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*)"
REPORT_MONTH = re.compile(rf"\bв\s+(?:(?:начале|конце|середине)\s+)?({MONTH_WORD})\b")
MONTH_YEAR = re.compile(rf"\b(?:в|на|к)\s+({MONTH_WORD})\s+(20\d\d)\b")
SENTENCE = re.compile(r"(?<=[.!?…])\s+|\n+")
WORD = re.compile(r"[а-яa-z0-9]{3,}")
STOP = set(
    "сколько календарных дней месяц месяцев лет позже раньше сдвинули начало объявленного "
    "первого первоначально первоначальной первый первым обещанного обещания названного конца "
    "самого раннего наконец почему уже итоге самом деле которые который столько раза раз "
    "сроком срока срок сроков сравнению решили объявляли начале вместо перед после".split()
)
STEM = RussianStemmer().stem
PRODUCT = {name: re.compile(pattern) for name, pattern in (
    ("air", r"\b(?:авиа\w*|аэропорт\w*|самолет\w*|полет\w*)\b"),
    ("boat", r"\b(?:теплоход\w*|судно|судна|катер\w*|причал\w*|речн\w*|по воде)\b"),
    ("parking", r"\b(?:парков\w*|стоянк\w*)\b"),
    ("incline", r"\b(?:фуникулер\w*|подъемник\w*)\b"),
    ("rope", r"\b(?:канатк\w*|канатн\w*\s+дорог\w*|воздушн\w*\s+переправ\w*)\b"),
    ("skates", r"\b(?:коньк\w*|айс-кросс\w*|ледов\w*\s+трасс\w*)\b"),
    ("road", r"\b(?:объезд\w*|проезд\w*|шоссе|автодорог\w*)\b"),
    ("rail", r"\b(?:трамва\w*|электричк\w*|поезд\w*|рельс\w*)\b"),
)}
PLACE_ADJECTIVE = re.compile(r"\b([а-я]{4,}?)(?:евск|овск|ынск|инск)(?:ий|ую|ая|ого|ой|ом)\b")
STRONG_PLAN = re.compile(r"\b(?:запуск\w*|сдела(?:ют|ет)|пройдет|станет|"
                         r"намеч\w*|состоится|буд(?:ет|ут))\b")
SCHEDULE_CUE = re.compile(r"\b(?:с|до|к|на|в)\s*$")
NAMED_ROUTE = re.compile(r"\b(?:до|из|в|между|под)\s+([А-ЯЁ][а-яё]{3,})\b")
TITLE_NAME = re.compile(r"\b[А-ЯЁ][а-яё]{4,}\b")
ORIGINAL = re.compile(r"\b(?:самог\w*\s+ранн\w*|первоначальн\w*|изначальн\w*)\b")
SYNONYMS = tuple((name, re.compile(pattern)) for name, pattern in (
    ("парковк", r"^(?:стоянк|парковк)"),
    ("плат", r"^(?:платн|оплат|плат$)"),
    ("рейс", r"^(?:авиарейс|рейс|самолет|авиасообщен)"),
    ("соревнован", r"^(?:гонк|соревнован|турнир|заезд)"),
    ("фуникулер", r"^(?:фуникулер|подъемник)"),
    ("канат", r"^канат"),
    ("дорог", r"^(?:объезд|проезд|дорог)"),
    ("метр", r"^(?:метр|подземк)"),
    ("кабин", r"^кабин"),
))


@dataclass(frozen=True)
class Endpoint:
    day: date
    pid: int
    published: date
    weight: float
    topic: frozenset
    kind: str


def normalize(text):
    return text.lower().replace("ё", "е")


def topic(text):
    words = {STEM(word) for word in WORD.findall(text) if word not in STOP}
    return frozenset(next((name for name, pattern in SYNONYMS if pattern.search(word)), word) for word in words)


def month_number(token):
    return next(i for i, prefix in enumerate(MONTHS, 1) if token.startswith(prefix))


def qualifying(question, unit):
    if not COMPARISON.search(question) or (not DAY.search(unit) and not MONTH.search(unit) and not YEAR.search(unit)):
        return None
    if not FIRST_QUESTION.search(question) and not REPORT_MONTH.search(question):
        return None
    revised = bool(REVISED.search(question)) and not ACTUAL_QUESTION.search(question)
    months = {month_number(match[1]) for match in REPORT_MONTH.finditer(question)}
    report_month = next(iter(months)) if len(months) == 1 else None
    return revised, report_month, "раньше" in question


def date_points(text, published, parse_dates):
    for day, point, kind in parse_dates(text, published):
        if kind in (1, 2, 3) and not END.search(text[max(0, point - 22):point]):
            yield day, point, "day"
    for hit in MONTH_YEAR.finditer(text):
        yield date(int(hit[2]), month_number(hit[1]), 1), hit.start(), "month"


def near_match(line, pattern):
    return [hit for hit in pattern.finditer(line)
            if not CONDITIONAL.search(line[max(0, hit.start() - 42):hit.start()])]


def source_pairs(article, published, parse_dates):
    for hit in CORRECTION.finditer(article):
        a = [day for day, _, kind in date_points(hit["before"], published, parse_dates) if kind == "day"]
        b = [day for day, _, kind in date_points(hit["after"], published, parse_dates) if kind == "day"]
        if a and b and min(a) != min(b):
            yield min(a), min(b)


def location_forms(text):
    words = set(WORD.findall(normalize(text)))
    return {word[:-1] if len(word) >= 4 and word[-1] in "аеёиоуыьюя" else word for word in words}


def named_places(question):
    return set().union(*(location_forms(hit[1]) for hit in NAMED_ROUTE.finditer(question)))


def product_modes(text):
    return {name for name, pattern in PRODUCT.items() if pattern.search(text)}


def subject_modes(question, ordered, documents):
    known = product_modes(question)
    if known:
        return known
    votes = Counter()
    for rank, pid in enumerate(ordered[:12], 1):
        for mode in product_modes(documents[pid][1][:650]):
            votes[mode] += 1 / sqrt(rank)
    if not votes:
        return set()
    best, mass = votes.most_common(1)[0]
    return {best} if mass >= 1.5 else set()


def collect(row, views, documents, weights, parse_dates, spec, modes=None, require_place=False):
    revised, month, _ = spec
    cutoff = date.fromisoformat(row.asked_at)
    total = sum(weights.values())
    plan, real, direct = {}, {}, {}
    location = PLACE_ADJECTIVE.search(normalize(row.question)) if modes else None
    routes = named_places(row.question) if require_place else set()
    for i, pid in enumerate(views, 1):
        published, article, article_words = documents[pid]
        article_overlap = article_words & weights.keys()
        if modes and not (product_modes(article[:950]) & modes):
            continue
        if location and not re.search(rf"\b{re.escape(location[1])}\w*", article):
            continue
        if routes and not routes <= location_forms(article):
            continue
        if len(article_overlap) < (1 if modes else 2):
            continue
        top_quality = sum(weights[w] for w in sorted(article_overlap)) / total
        for first, last in source_pairs(article, published, parse_dates):
            if top_quality >= 0.30:
                direct[(first, last, pid)] = top_quality
        lines = [text for text in SENTENCE.split(article) if text.strip()][:50]
        for j, line in enumerate(lines):
            around = " ".join(lines[max(0, j - 1):j + 2])[:950]
            local_words, scene = topic(line[:500]), topic(around)
            overlap, adjacent = weights.keys() & local_words, weights.keys() & scene
            minimum = 1 if modes else 2
            if len(adjacent) < minimum and not (overlap and top_quality >= 0.46):
                if not modes or not article_overlap or j > 3:
                    continue
            strength = (0.50 * sum(weights[w] for w in sorted(overlap))
                        + 0.26 * sum(weights[w] for w in sorted(adjacent))) / total
            strength += 0.24 * top_quality + 0.065 / sqrt(i)
            points = list(date_points(line, published, parse_dates))
            old = RETRO.search(line)
            future = near_match(line, PLAN) or near_match(around, PLAN)
            if modes:
                future = future or near_match(around, STRONG_PLAN)
            if old or future:
                options = [(d, k) for d, position, k in points if abs((d - published).days) <= 740
                           and (d >= published - timedelta(days=1) or old)
                           and (not modes or min(abs(position - m.start()) for m in future or [old]) <= 210
                                or SCHEDULE_CUE.search(line[max(0, position - 15):position]))]
                if options:
                    value, kind = min(options)
                    label = "old" if old else "scheduled"
                    offset = 0.07 if old else 0
                    endpoint = Endpoint(value, pid, published, strength + offset, scene, kind)
                    key = (label, value, pid)
                    if key not in plan or endpoint.weight > plan[key].weight:
                        plan[key] = endpoint
            if revised:
                continue
            actual = near_match(line, DONE)
            if not actual:
                continue
            reliable = [d for d, point, k in points if k == "day" and 0 <= (published-d).days <= 14
                        and min(abs(hit.start() - point) for hit in actual) <= 75]
            relatives = [published - timedelta(days=int("вчера" in hit[0])) for hit in RELATIVE.finditer(line)
                         if min(abs(hit.start() - verb.start()) for verb in actual) <= 100]
            value = min(relatives or reliable or [published])
            if value > cutoff:
                continue
            endpoint = Endpoint(value, pid, published, strength + (0.10 if relatives else 0.04), scene, "actual")
            key = (value, pid)
            if key not in real or endpoint.weight > real[key].weight:
                real[key] = endpoint
    return plan, real, direct


def ordered_endpoints(offers, earliest, band):
    if not offers:
        return []
    peak = max(x.weight for x in offers)
    strong = [hit for hit in offers if hit.weight >= max(0.17, peak - band)]
    if earliest:
        return sorted(strong, key=lambda x: (x.day, -x.weight, x.pid))[:7]
    return sorted(strong, key=lambda x: (-x.weight, x.day, x.pid))[:12]


def pairing(plan, real, spec, question, unit, strict_mode=False, prefer_original_source=False):
    revised, known_month, earlier = spec
    options = list(plan.values())
    baseline = [hit for hit in options if known_month is None or hit.published.month == known_month]
    if MONTH.search(unit):
        well_defined = [x for x in baseline if x.kind == "month"]
        if well_defined and FIRST_QUESTION.search(question):
            baseline = well_defined
    elif DAY.search(unit):
        baseline = [x for x in baseline if x.kind == "day"]
    if YEAR.search(unit):
        dated = [x for x in baseline if x.kind == "day" or x.kind == "month"]
        baseline = dated
    starts = ordered_endpoints(baseline, known_month is None, 0.29 if strict_mode else 0.19)
    pairs = []
    for initial in starts:
        next_stage = [event for event in (options if revised else real.values())
                      if event.pid != initial.pid and (event.day < initial.day if earlier else event.day > initial.day)
                      and event.published >= initial.published]
        if revised:
            next_stage = [event for event in next_stage if event.day >= event.published
                          and ("scheduled", event.day, event.pid) in plan]
        for event in ordered_endpoints(next_stage, not revised, 0.17):
            shared = len(event.topic & initial.topic) / max(1, min(len(event.topic), len(initial.topic)))
            strength = 0.52 * min(initial.weight, event.weight) + 0.37 * max(initial.weight, event.weight) + 0.11 * shared
            pairs.append((strength, initial, event))
    if not pairs:
        return None
    peak = max(item[0] for item in pairs)
    close = [item for item in pairs if item[0] >= peak - (0.13 if strict_mode else 0.065)]
    if earlier:
        return max(close, key=lambda x: (x[2].published, x[0], -x[2].pid))
    return min(close, key=lambda x: (x[1].day, x[2].day,
                                    x[1].published if prefer_original_source else date.min, -x[0]))


def amount(start, end, unit, question):
    a, b = sorted((start, end))
    if DAY.search(unit):
        return (b - a).days
    if YEAR.search(unit):
        return b.year - a.year
    full = int("полн" in question and b.day < a.day)
    return (b.year - a.year) * 12 + b.month - a.month - full


def lookup_by_topic(row, views, modes, posts, days, normalized, query):
    """Reuse an object name from the currently retrieved articles within 24 sources."""
    text = normalize(row.question)
    parsed = qualifying(text, row.unit)
    if not modes or parsed[0] or not (parsed[1] or ORIGINAL.search(text)):
        return views
    aliases = Counter(
        word for pid in views[:10] if product_modes(normalized.at[pid][:650]) & modes
        for word in {STEM(normalize(x)) for x in TITLE_NAME.findall(posts.at[pid, "text"][:680])}
    )
    topic_names = {word for word, count in aliases.items() if count >= 2 and word not in query}
    place = PLACE_ADJECTIVE.search(text)
    if place:
        topic_names = {place[1]}
    if not topic_names:
        return views
    allowed = normalized.str.contains("|".join(PRODUCT[m].pattern for m in sorted(modes)), regex=True)
    time = days <= row.asked_at
    if parsed[1]:
        stages = normalized.str.contains(DONE)
    else:
        stages = normalized.str.contains(RETRO) & normalized.str.contains(MONTH_YEAR)
    candidate = normalized.loc[allowed & time & stages]
    scored = []
    counts = Counter()
    for pid, article in candidate.items():
        words = topic(article[:850])
        matching = topic_names & words
        if matching:
            counts.update(matching)
            scored.append((pid, matching, query & words))
    if not scored:
        return views
    named_weight = {word: 1 + log((len(candidate) + 1) / (counts[word] + 1)) for word in topic_names}
    scored.sort(key=lambda hit: (
        -(sum(named_weight[word] for word in sorted(hit[1])) + 0.70 * len(hit[2])), hit[0]
    ))
    replacement = [pid for pid, _, _ in scored[:8]]
    return list(dict.fromkeys([*views[:16], *replacement, *views[16:]]))[:24]


def route_revision(row, view, documents, modes, parse_dates):
    names = named_places(row.question)
    if not names or not modes:
        return None
    offers = {}
    for pid in view:
        pub, article, _ = documents[pid]
        head = article[:950]
        if not names <= location_forms(head) or not (product_modes(head) & modes):
            continue
        if not near_match(head, PLAN) and not near_match(head, STRONG_PLAN):
            continue
        dates = [d for d, _, kind in date_points(head, pub, parse_dates)
                 if kind == "day" and pub <= d <= pub + timedelta(days=366)]
        if dates:
            offers.setdefault(min(dates), []).append((pub, pid))
    accepted = {day: sorted(posts) for day, posts in offers.items() if len(posts) >= 2}
    if len(accepted) < 2:
        return None
    first = min(accepted, key=lambda day: (accepted[day][0][0], day))
    second = max(accepted, key=lambda day: (accepted[day][0][0], day))
    if first == second or accepted[first][0][0] >= accepted[second][0][0]:
        return None
    return first, second, [pid for day in (first, second) for _, pid in accepted[day][:2]]


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def ranking(folder, checksum):
    file = next(p for p in INPUT.rglob("ranks.json") if p.parent.name == folder)
    data = file.read_bytes()
    assert sha256(data).hexdigest() == json.loads(file.with_name("metrics.json").read_bytes())[checksum]
    return json.loads(data)


def interval(old, new, groups):
    frame = pd.DataFrame(
        [(groups.at[k], row["w"], row["w"] * (new[k]["s"] - row["s"]))
         for k, row in old.items()], columns=["group", "weight", "gain"],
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
    fields = ("timeline", "agreement", "explicit-correction", "domain", "domain-agreement", "named-agreement", "topic-lookup", "route-revision")
    arms = {name: archive.copy() for name in fields}
    records = {}
    normalized = posts.text.str.lower().str.replace("ё", "е", regex=False)
    for row in questions.itertuples():
        k = row.Index
        text = normalize(row.question)
        spec = qualifying(text, row.unit) if row.answer_format == "number" else None
        query = topic(text)
        if spec is None or len(query) < 2:
            continue
        prior = list(map(int, archive.at[k, "evidence"].split()))
        views = [list(dict.fromkeys([*prior, *map(int, ids)]))[:24]
                 for ids in (adapted[k]["adapted"], background[k]["background"])]
        ids = set().union(*views)
        assert all(days.at[pid] <= row.asked_at for pid in ids)
        documents = {}
        for pid in ids:
            article = normalize(posts.at[pid, "text"])
            documents[pid] = date.fromisoformat(days.at[pid]), article, topic(article)
        frequencies = Counter(word for _, _, terms in documents.values() for word in terms & query)
        weights = {word: 1 + log((len(ids) + 1) / (frequencies[word] + 1)) for word in sorted(query)}
        evidence = [collect(row, view, documents, weights, parse_dates, spec) for view in views]
        options = [pairing(plan, actual, spec, text, row.unit) for plan, actual, _ in evidence]
        variants = {}
        if result := next((item for item in options if item), None):
            strength, left, right = result
            variants["timeline"] = (amount(left.day, right.day, row.unit, text), [left.pid, right.pid])
        a, b = options
        if a and b and [p.day for p in a[1:]] == [p.day for p in b[1:]] and min(a[0], b[0]) >= 0.27:
            variants["agreement"] = (amount(a[1].day, a[2].day, row.unit, text),
                                     [a[1].pid, a[2].pid, b[1].pid, b[2].pid])
        both = evidence[0][2].keys() & evidence[1][2].keys()
        if spec[0] and both:
            compatible = [item for item in both if (item[1] < item[0]) == spec[2]]
            if compatible:
                left, right, proof = max(compatible, key=lambda x: (evidence[0][2][x], -x[2]))
                anchors = [ep.pid for plan, _, _ in evidence for ep in plan.values() if ep.day == left
                           and (spec[1] is None or ep.published.month == spec[1]) and ep.pid != proof]
                if anchors or spec[1] is None:
                    variants["explicit-correction"] = (amount(left, right, row.unit, text), [proof, *anchors])
        active_modes = [subject_modes(text, view, documents) for view in views]
        domain_pairs = []
        for view, modes in zip(views, active_modes, strict=True):
            if modes and not YEAR.search(row.unit):
                p, occurred, _ = collect(row, view, documents, weights, parse_dates, spec, modes=modes)
                domain_pairs.append(pairing(p, occurred, spec, text, row.unit, strict_mode=True))
            else:
                domain_pairs.append(None)
        x, y = domain_pairs
        if x:
            variants["domain"] = (amount(x[1].day, x[2].day, row.unit, text), [x[1].pid, x[2].pid])
        if (x and y and active_modes[0] == active_modes[1]
                and [p.day for p in x[1:]] == [p.day for p in y[1:]] and min(x[0], y[0]) >= 0.20):
            variants["domain-agreement"] = (amount(x[1].day, x[2].day, row.unit, text),
                                            [x[1].pid, x[2].pid, y[1].pid, y[2].pid])
        for name, replace in (("named-agreement", False), ("topic-lookup", True)):
            chosen_views = [lookup_by_topic(row, view, modes, posts, days, normalized, query) if replace else view
                            for view, modes in zip(views, active_modes, strict=True)]
            if replace and chosen_views == views:
                continue
            resolved = []
            for view, modes in zip(chosen_views, active_modes, strict=True):
                if not modes or YEAR.search(row.unit):
                    resolved.append(None)
                    continue
                for pid in view:
                    if pid not in documents:
                        assert days.at[pid] <= row.asked_at
                        article = normalized.at[pid]
                        documents[pid] = date.fromisoformat(days.at[pid]), article, topic(article)
                planned, actual, _ = collect(row, view, documents, weights, parse_dates, spec, modes=modes, require_place=True)
                resolved.append(pairing(planned, actual, spec, text, row.unit, strict_mode=True, prefer_original_source=True))
            first, second = resolved
            if (first and second and active_modes[0] == active_modes[1]
                    and [endpoint.day for endpoint in first[1:]] == [endpoint.day for endpoint in second[1:]]
                    and min(first[0], second[0]) >= 0.20):
                proofs = [hit.pid for pair in resolved for hit in pair[1:]]
                variants[name] = (amount(first[1].day, first[2].day, row.unit, text), proofs)
        paired_notices = [route_revision(row, view, documents, modes, parse_dates)
                          for view, modes in zip(views, active_modes, strict=True)] if spec[0] else [None, None]
        first, second = paired_notices
        if first and second and first[:2] == second[:2] and ((first[1] < first[0]) == spec[2]):
            variants["route-revision"] = (amount(first[0], first[1], row.unit, text), first[2] + second[2])
        for name, (value, proofs) in variants.items():
            refs = list(dict.fromkeys([*proofs, *prior]))[:5]
            arms[name].loc[k] = str(value), " ".join(map(str, refs))
        records[k] = {
            "options": [None if not pair else [pair[0], str(pair[1].day), pair[1].pid, str(pair[2].day), pair[2].pid]
                        for pair in options],
            "domain": [None if not pair else [pair[0], str(pair[1].day), pair[1].pid, str(pair[2].day), pair[2].pid]
                       for pair in domain_pairs],
            "modes": [sorted(mode) for mode in active_modes],
            "route-revision": [None if not pair else [str(pair[0]), str(pair[1]), pair[2]] for pair in paired_notices],
            "variants": variants,
        }

    raw = json.dumps(records, sort_keys=True).encode()
    (OUT / "candidates.json").write_bytes(raw)
    gold = {item["id"]: item for item in score.load_gold([str(data / "train.csv")])}
    report = {"scope": {part: sum(k in sub.index for k in records) for part, sub in (("train", train), ("test", test))},
              "candidates_sha256": sha256(raw).hexdigest(), "arms": {}}
    for label, frame in {"archive": archive, **arms}.items():
        files = {}
        for part, original in (("train", train), ("test", test)):
            sub = frame.loc[original.index]
            path = OUT / f"{label}-{part}.csv"
            sub.to_csv(path)
            parsed = submission.read_csv(path, ["qid", "answer", "evidence"], exact=True)
            assert not submission.validate_rows(parsed, submission.read_csv(data / f"{part}.csv", ["qid", "answer_format"]), set(posts.index))
            assert all(days.at[int(pid)] <= original.at[k, "asked_at"] for k, refs in sub.evidence.items() for pid in refs.split())
            if part == "test":
                assert sub.index.equals(read(data / "sample_submission.csv").index)
            files[part] = dict(changed=int(sub.ne(archive.loc[original.index]).any(axis=1).sum()),
                               sha256=sha256(path.read_bytes()).hexdigest())
        rows = {k: score.score_item(item, dict(answer=frame.at[k, "answer"], evidence=frame.at[k, "evidence"].split()))
                for k, item in gold.items()}
        if label == "archive":
            baseline = rows
        report["arms"][label] = dict(score=score.total(list(rows.values())),
                                     scope_score=score.total([rows[k] for k in records if k in rows]),
                                     paired_group_ci=interval(baseline, rows, groups), files=files)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    run()

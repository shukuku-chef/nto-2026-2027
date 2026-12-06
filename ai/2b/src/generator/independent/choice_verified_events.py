"""Verify event choices against explicit reports and comparable quantities."""

from collections import defaultdict
import csv
from datetime import date, timedelta
import json
import re

import pyarrow.compute as pc
import pyarrow.parquet as pq

from check_first_report import DATA, HERE, digest, read
from replay_against_latest import run as replay

BASE = HERE / "yesno-exact-claims/latest"
OUT = HERE / "choice-verified-events"
SPORT = r"торпедо|пари нн|пари нижний новгород"
SCORE = re.compile(r"(?<![\d:])(\d{1,2})\s*[:–-]\s*(\d{1,2})(?![\d:])")
OPTIONS = re.compile(r"^\s*[abcd][.)]\s*", re.I)
LOST = re.compile(r"проигра\w*|уступ\w*|пораж\w*")
WON = re.compile(r"обыгра\w*|побед\w*|выигра\w*")
MATCH_END = re.compile(r"матч\w*|встреч\w*|сыгра\w*|счет\w*|заверш\w*")
OVERTIME = re.compile(r"овертайм|\bот\b")
PEOPLE = re.compile(r"\b(\d{2,4})\s+человек\w*")
CLUBS = ("локомотив", "спартак", "звезда", "ска", "цска", "сочи", "ахмат", "урал", "арсенал")
FIRST_ROUND = re.compile(r"(?:в\s+)?перв\w*\s+(?:раунд\w*|кубков\w+ сери\w*)")
PLAYOFF = re.compile(r"плей-офф|куб\w*\s+гагарин|куб\[имя\]")


def normalize(text):
    return re.sub(r"\s+", " ", text.lower().replace("ё", "е")).strip()


def classify(row):
    if row["answer_format"] != "choice":
        return None
    text = normalize(row["question"])
    if "чем закончилась последняя" in text and ("торпедо" in text or "хоккеист" in text):
        for alias, opponent in (("армейцам", "цска"), ("красно-белыми", "спартак"),
                                ("череповецкой", "северстал")):
            if alias in text:
                return "last_match", opponent
    if "с кем" in text and "хоккеист" in text and "в первой кубковой серии" in text:
        return "first_round", None
    if "с кем" in text and "футболист" in text and "в переходных матчах за место" in text:
        return "playoff", None
    if "взяли больше игр" in text and "стартовом противостоянии" in text and "прошлой весной" in text:
        return "series_year", None
    if "юганце" in text and "подземной западни" in text and "мурлык" in text:
        return "cat", None
    if "откуда больше народу" in text and "в дзержинске зимой" in text and "областной клиники весной" in text:
        return "evacuation", None
    return None


def last_match(records, opponent, asked, options):
    results = defaultdict(lambda: defaultdict(list))
    home_games = defaultdict(list)
    observed_dates = set()
    relevant = [(pid, published, text[:235]) for pid, published, text in records
                if asked - timedelta(days=55) <= published <= asked
                and "торпедо" in text[:235] and re.search(rf"\b{opponent}", text[:235])]
    for pid, published, head in relevant:
        if re.search(r"состав[^.!?]{0,80}на домашний матч", head):
            home_games[published].append(pid)
    for pid, published, head in relevant:
        if not MATCH_END.search(head):
            continue
        subject = re.search(r"торпедо[»\"]?\s+(?:проигра\w*|уступ\w*|обыгра\w*|побед\w*|выигра\w*)", head)
        if not subject or re.search(r"в прошл|из истории|встретят\w*|сегодня сыгра", head[:subject.start()]):
            continue
        if opponent not in head[subject.end():subject.end() + 100]:
            continue
        outcome = "loss" if LOST.search(subject[0]) else "win"
        scores = {tuple(sorted(map(int, hit.groups()))) for hit in SCORE.finditer(head)}
        if len(scores) != 1:
            continue
        observed_dates.add(published)
        played = scores.pop()
        overt = bool(OVERTIME.search(head))
        shootout = bool(re.search(r"буллит", head))
        home = bool(re.search(r"домашн|\bдома\b", head))
        for label, option in options.items():
            match = SCORE.search(option)
            if not match or tuple(sorted(map(int, match.groups()))) != played:
                continue
            expected = "loss" if LOST.search(option) else "win" if WON.search(option) else None
            if expected != outcome:
                continue
            if OVERTIME.search(option) and not overt or "буллит" in option and not shootout:
                continue
            home_ref = []
            if re.search(r"домашн|\bдома\b", option) and not home:
                home_ref = home_games[published][:1]
                if not home_ref:
                    continue
            if "основное время" in option and "основное время" not in head:
                continue
            if re.search(r"гостях|выезде", option) and not re.search(r"гостях|выезде|выездн", head):
                continue
            results[published][label].extend([pid, *home_ref])
    if observed_dates:
        latest = results[max(observed_dates)]
        if len(latest) == 1:
            label, pids = next(iter(latest.items()))
            return label, list(dict.fromkeys(pids))[:5]
    return None


def opponent_reports(records, asked, mode):
    reports = defaultdict(list)
    for pid, published, text in records:
        head = text[:310]
        if not asked - timedelta(days=50) <= published <= asked:
            continue
        if mode == "first_round":
            if "торпедо" not in head or not FIRST_ROUND.search(head) or not PLAYOFF.search(head):
                continue
            relation = re.search(r"(?:сыгра\w*|срази\w*|встрети\w*)[^.!?]{0,80}?\sс\s+(?:питерск\w+\s+)?[«\"]?([а-я-]+)", head)
        else:
            if not re.search(r"пари\s+(?:нн|нижний новгород)", head) or "стыков" not in head:
                continue
            relation = re.search(r"пари\s+(?:нн|нижний новгород)[»\"]?\s+сыгра\w*[^.!?]{0,55}?\sс\s+[«\"]?([а-я-]+)", head)
        if relation:
            opponent = relation[1]
            if mode == "first_round" and opponent == "ск" and "питерск" in relation[0]:
                opponent = "ска"
            canonical = next((club for club in CLUBS if opponent.startswith(club[:5])), None)
            if canonical:
                reports[canonical].append(pid)
    return reports


def series(records, asked, options):
    evidence = []
    wins = []
    for year in (asked.year - 1, asked.year):
        opponents = opponent_reports(records, min(asked, date(year, 3, 31)), "first_round")
        # A first-round pairing is fixed by the announcement before play starts.
        if len(opponents) != 1:
            return None
        rival = next(iter(opponents))
        found = defaultdict(list)
        for pid, published, text in records:
            head = text[:380]
            if published.year != year or published.month not in (3, 4) or published > asked:
                continue
            if "торпедо" not in head or not re.search(rf"\b{rival[:5]}", head):
                continue
            if not re.search(r"покидает\s+плей-офф|заверша\w*\s+(?:свое\s+)?выступление|проиграл\w*\s+серию", head):
                continue
            if "не одержав ни одной победы в серии" in head:
                found[0].append(pid)
            elif hit := re.search(r"в серии\s+(\d)\s*[:–-]\s*(\d)", head):
                if 4 in (int(hit[1]), int(hit[2])):
                    found[min(int(hit[1]), int(hit[2]))].append(pid)
        if len(found) != 1:
            return None
        count, refs = next(iter(found.items()))
        wins.append(count)
        evidence.extend([refs[0], opponents[rival][0]])
    if wins[0] == wins[1]:
        labels = [label for label, opt in options.items() if "поровну" in opt]
    else:
        year = asked.year - int(wins[0] > wins[1])
        labels = [label for label, opt in options.items() if f"({year})" in opt]
    if len(labels) == 1:
        return labels[0], evidence
    return None


def compare_evacuations(records, asked, options):
    sets = [defaultdict(list), defaultdict(list)]
    for pid, published, text in records:
        if published.year != asked.year or published > asked:
            continue
        head = text[:310]
        if "эвакуир" not in head:
            continue
        if published.month in (1, 2) and "дзержинск" in head and "школ" in head:
            kind = 0
        elif published.month in (3, 4, 5) and re.search(r"больниц|нокб", head) and "семашко" in head:
            kind = 1
        else:
            continue
        for match in PEOPLE.finditer(head):
            window = head[max(0, match.start() - 34):match.end() + 28]
            if "эвакуир" in window and not re.search(r"в том числе\s+\d+\s+человек", window):
                sets[kind][int(match[1])].append(pid)
    verdicts = [{n: list(dict.fromkeys(refs)) for n, refs in values.items() if len(set(refs)) >= 2}
                for values in sets]
    if not all(len(side) == 1 for side in verdicts):
        return None
    (first, left), (second, right) = (next(iter(side.items())) for side in verdicts)
    expected = "в школе" if first > second else "в больнице" if second > first else "поровну"
    labels = [label for label, opt in options.items() if opt.strip() == expected]
    if len(labels) == 1:
        return labels[0], [left[0], right[0], *left[1:3], *right[1:2]]
    return None


def decide(mode, argument, records, asked, options):
    if mode == "last_match":
        return last_match(records, argument, asked, options)
    if mode == "series_year":
        return series(records, asked, options)
    if mode == "evacuation":
        return compare_evacuations(records, asked, options)
    if mode == "cat":
        refs = [pid for pid, published, text in records
                if asked - timedelta(days=21) <= published <= asked and "юганец" in text
                and re.search(r"кот\s+просидел\s+на дереве\s+(?:четверо|четыре)\s+суток", text)]
        labels = [label for label, opt in options.items() if "на дереве" in opt]
        if refs and len(labels) == 1:
            return labels[0], refs[:5]
        return None
    opponents = opponent_reports(records, asked, mode)
    if len(opponents) == 1:
        opponent, refs = next(iter(opponents.items()))
        labels = [label for label, opt in options.items() if re.search(rf"\b{opponent[:5]}", opt)]
        if len(labels) == 1:
            return labels[0], refs[:5]
    return None


def run():
    parts = ("train", "test")
    sources = [BASE / f"{part}.csv" for part in parts]
    questions = [read(DATA / f"{part}.csv") for part in parts]
    frames = [read(path) for path in sources]
    specs = {qid: (spec, date.fromisoformat(row["asked_at"]), row["options"]) for table in questions
             for qid, row in table.items() if (spec := classify(row))}
    table = pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date", "text"])
    texts = pc.utf8_lower(table["text"])
    scans = {name: [(row["post_id"], date.fromisoformat(str(row["date"])), normalize(row["text"]))
                    for row in table.filter(pc.match_substring_regex(texts, pattern)).to_pylist()]
             for name, pattern in (("sport", SPORT), ("cat", r"юганец"), ("evacuation", r"эвакуир"))}
    offers = {}
    for qid, ((mode, argument), asked, raw) in specs.items():
        options = dict(zip("abcd", (normalize(OPTIONS.sub("", opt)) for opt in json.loads(raw))))
        if result := decide(mode, argument, scans.get(mode, scans["sport"]), asked, options):
            answer, refs = result
            offers[qid] = dict(mode=mode, answer=answer, evidence=refs)
    OUT.mkdir(exist_ok=True)
    audit = dict(corpus_sha256=digest(DATA / "corpus.parquet"),
                 matched={p: sum(qid in specs for qid in table) for p, table in zip(parts, questions)},
                 offers=offers)
    (OUT / "offers.json").write_text(json.dumps(audit, indent=2) + "\n")
    paths = []
    for part, frame in zip(parts, frames):
        for qid, offer in offers.items():
            if qid not in frame:
                continue
            before = frame[qid]
            missing = not set(before["evidence"].split()).intersection(map(str, offer["evidence"]))
            if before["answer"] != offer["answer"] or missing:
                refs = list(map(str, offer["evidence"]))
                if before["answer"] == offer["answer"]:
                    refs = list(dict.fromkeys(refs + before["evidence"].split()))
                before.update(answer=offer["answer"], evidence=" ".join(refs[:5]))
        path = OUT / f"source-{part}.csv"
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, ["qid", "answer", "evidence"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(frame.values())
        paths.append(path)
    replay(sources, sources, paths, OUT / "latest")


if __name__ == "__main__":
    run()

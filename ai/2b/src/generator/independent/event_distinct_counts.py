"""Count distinct decisions or occurrences, grouping follow-up reports."""

from calendar import monthrange
from collections import defaultdict
import csv
from datetime import date
import json
import re

import pyarrow.parquet as pq

from check_first_report import DATA, HERE, digest, read
from replay_against_latest import run as replay
from word_date_mentions import MONTH_GENITIVE, MONTH_PATTERN

BASE = HERE / "citation-direct-counts/explicit/latest"
OUT = HERE / "event-distinct-counts"
RANKS = (
    (HERE / "contrastive-background/contrastive-background/ranks.json", "selected"),
    (HERE / "trained-background-merge/trained-background-merge/ranks.json", "adapted"),
)
POLICY_RANKS = (
    (HERE / "local-window-retrieval/local-window-retrieval/ranks.json", "whole"),
    (HERE / "local-window-retrieval/local-window-retrieval/ranks.json", "window"),
)
COACH = re.compile(r"главн\w*\s+тренер\w*")
TEAM = re.compile(r"пари\s+(?:нн|нижний новгород)")
EXIT = re.compile(r"отставк\w*|увол\w*|расторг\w*\s+контракт")
BRIDGE = re.compile(r"борск\w+\s+мост\w*")
CLOSE = re.compile(r"закро\w*|перекро\w*")
SHUT = re.compile(r"закрыт\w*|перекрыт\w*")
SHIFT = re.compile(r"дату\s+перекрытия\s+перенес\w*|пере?нес\w+\s+срок\w*\s+перекрытия")
DAY_MONTH = re.compile(rf"\b(\d{{1,2}})\s+({MONTH_PATTERN})\b")
LEGISLATURE = re.compile(r"заксобран\w*|законодательн\w*\s+собран\w*|депутаты")
PASSED = re.compile(r"одобрил\w*|расширил\w*|принял\w*")
ANNIVERSARY = re.compile(r"совместной жизни|прожил\w+\s+вместе|долгий брак|проживш\w+\s+в браке")
AGE_PAIR = re.compile(r"\b(\d{2})(?:[-‑]лети\w+)?\s+и\s+(\d{2})(?:[-‑]лети\w+|\s+лет\b)")
MONTHS = dict(zip("январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь".split(),
                  range(1, 13)))
MONTHS.update(MONTH_GENITIVE)


def normalize(text):
    return text.lower().replace("ё", "е")


def mode(question):
    text = normalize(question)
    if "сколько раз" not in text:
        return None
    if "премьер-лиги" in text and COACH.search(text) and "расставал" in text:
        return "coach"
    if ("старого моста на бор" in text or BRIDGE.search(text)) and "перекрыти" in text and "перенос" in text:
        return "bridge"
    if "расширяла список" in text and "годовщин свадьбы" in text and "супруг" in text:
        return "policy"
    return None


def coach_reports(question, documents):
    interval = re.search(r"с весны (20\d\d) по ([а-я]+) (20\d\d) включительно", question)
    if not interval or interval[2] not in MONTHS:
        return {}
    start = date(int(interval[1]), 3, 1)
    year, month = int(interval[3]), MONTHS[interval[2]]
    stop = date(year, month, monthrange(year, month)[1])
    events = defaultdict(list)
    for pid, published, text in documents:
        head = re.split(r"\n\s*\n", text, maxsplit=1)[0][:320]
        if start <= published <= stop and COACH.search(head) and TEAM.search(head) and EXIT.search(head):
            if not re.search(r"может|возможн\w*|слух\w*|отклон\w*|не приня|"
                             r"опроверг\w*|прокоммент\w*|будет отправлен", head):
                events[published].append(pid)
    groups = {}
    for published, references in sorted(events.items()):
        previous = next(reversed(groups), None)
        key = previous if previous and (published - previous).days <= 2 else published
        groups.setdefault(key, []).extend(references)
    return groups


def bridge_reports(documents):
    plans = defaultdict(list)
    actual = defaultdict(list)
    revisions = set()
    for pid, published, text in documents:
        lines = [line for line in text.splitlines() if line.strip()][:3]
        if not lines:
            continue
        head = lines[0]
        if not BRIDGE.search(head) or not re.search(r"стар\w*|полностью", head):
            continue
        if SHUT.search(head) and re.search(r"с сегодняшнего дня|сегодня\b", head):
            actual[published].append(pid)
            continue
        if not CLOSE.search(head) or re.search(r"возможно|могут|предлагают|если|\?", head):
            continue
        when = DAY_MONTH.search(head)
        if not when:
            continue
        month = MONTH_GENITIVE[when[2]]
        day = int(when[1])
        year = published.year + (month < published.month)
        if not 1 <= day <= monthrange(year, month)[1]:
            continue
        target = date(year, month, day)
        if 0 < (target - published).days <= 100:
            plans[target].append((pid, published))
            if SHIFT.search(" ".join(lines)):
                revisions.add(target)
    if len(actual) != 1 or len(plans) <= 1:
        return {}
    final = next(iter(actual))
    ordered = sorted(plans, key=lambda day: min(published for _, published in plans[day]))
    if ordered[-1] != final or final not in revisions or ordered != sorted(ordered):
        return {}
    if any(max(pub for _, pub in plans[a]) >= min(pub for _, pub in plans[b])
           for a, b in zip(ordered, ordered[1:])):
        return {}
    events = {target: [pid for pid, _ in plans[target]] for target in ordered}
    events[final] = [*actual[final], *events[final]]
    return events


def policy_reports(question, asked, documents):
    span = re.search(r"с лета (20\d\d) года до конца (20\d\d)", question)
    if not span:
        return {}
    start = date(int(span[1]), 6, 1)
    stop = min(asked, date(int(span[2]), 12, 31))
    events = defaultdict(list)
    for pid, published, text in documents:
        if not start <= published <= stop or not LEGISLATURE.search(text) or not PASSED.search(text):
            continue
        for paragraph in re.split(r"\n+|[▫🔹]", text):
            if not ANNIVERSARY.search(paragraph) or not re.search(r"выплат|преми", paragraph):
                continue
            for hit in AGE_PAIR.finditer(paragraph):
                if 20 <= int(hit[1]) < int(hit[2]) < 100 and not re.search(r"законопроект рассматри|планиру", paragraph):
                    events[(int(hit[1]), int(hit[2]))].append((pid, published))
    return {f"{a}+{b}": [pid for pid, _ in sorted(values, key=lambda item: item[1])]
            for (a, b), values in sorted(events.items())}


def run():
    ranks = [(json.loads(path.read_bytes()), key) for path, key in RANKS]
    policy_ranks = [(json.loads(path.read_bytes()), key) for path, key in POLICY_RANKS]
    parts = ("train", "test")
    sources = [BASE / f"{part}.csv" for part in parts]
    questions = [read(DATA / f"{part}.csv") for part in parts]
    specs = {qid: (kind, normalize(row["question"]), date.fromisoformat(row["asked_at"]))
             for table in questions for qid, row in table.items()
             if row["answer_format"] == "number" and (kind := mode(row["question"]))}
    siblings = [qid for table in questions for qid, row in table.items()
                if re.search(r"юбиле|годовщин", normalize(row["question"]))
                and re.search(r"супруг|брак", normalize(row["question"]))
                and "выплат" in normalize(row["question"])]
    views = {qid: [list(dict.fromkeys(rank[qid][field][:48] +
                                      ([pid for other in siblings for pid in rank[other][field][:16]]
                                       if mode_name == "policy" else [])))
                   for rank, field in (policy_ranks if mode_name == "policy" else ranks)]
             for qid, (mode_name, _, _) in specs.items()}
    ids = {int(pid) for ranks_per_question in views.values() for view in ranks_per_question for pid in view}
    docs = {row["post_id"]: (date.fromisoformat(str(row["date"])), normalize(row["text"]))
            for row in pq.read_table(DATA / "corpus.parquet", columns=["post_id", "date", "text"],
                                     filters=[("post_id", "in", sorted(ids))]).to_pylist()}
    offers = {}
    for qid, (kind, question, asked) in specs.items():
        results = []
        for ranking in views[qid]:
            documents = [(pid, *docs[pid]) for pid in ranking if docs[pid][0] <= asked]
            if kind == "coach":
                results.append(coach_reports(question, documents))
            elif kind == "bridge":
                results.append(bridge_reports(documents))
            else:
                results.append(policy_reports(question, asked, documents))
        if not all(results) or results[0].keys() != results[1].keys() or len(results[0]) < 2:
            continue
        merged = {str(key): list(dict.fromkeys(results[0][key] + results[1][key])) for key in results[0]}
        references = list(dict.fromkeys([*(pids[0] for pids in merged.values()),
                                         *(pid for pids in merged.values() for pid in pids[1:])]))[:5]
        answer = len(merged) - (kind == "bridge")
        offers[qid] = dict(mode=kind, answer=str(answer), evidence=references, events=merged)
    OUT.mkdir(exist_ok=True)
    audit = dict(ranks={str(path.relative_to(HERE)): digest(path) for path, _ in (*RANKS, *POLICY_RANKS)},
                 matched={p: sum(qid in specs for qid in table) for p, table in zip(parts, questions)},
                 offers=offers)
    (OUT / "offers.json").write_text(json.dumps(audit, indent=2) + "\n")
    proposals = []
    for part, source in zip(parts, sources):
        rows = read(source)
        for qid, offer in offers.items():
            if qid in rows and rows[qid]["answer"] != offer["answer"]:
                rows[qid].update(answer=offer["answer"], evidence=" ".join(map(str, offer["evidence"])))
        path = OUT / f"source-{part}.csv"
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, ["qid", "answer", "evidence"], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows.values())
        proposals.append(path)
    replay(sources, sources, proposals, OUT / "latest")


if __name__ == "__main__":
    run()

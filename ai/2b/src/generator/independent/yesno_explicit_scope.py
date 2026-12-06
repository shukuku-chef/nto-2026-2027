"""Read explicit permission, partial completion, and confirmed plans."""

from collections import Counter
from datetime import date
from hashlib import sha256
import json
from math import log, sqrt
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/yesno-explicit-activity")
SENTENCE = re.compile(r"(?<=[.!?…])\s+|\n+")
WORD = re.compile(r"[а-яa-z0-9]{4,}")
STOP = set("можно сейча офици было какой этому котор время этого имени могут уже закан закон начин запла постр планы "
           "плани этот здесь тольк местн нашег реги области такж месте перед сообщ".split())
WATER = re.compile(r"\bкупат\w*|\bискупат\w*")
TRAIL = re.compile(r"\bэкотроп\w*")
CURRENT = re.compile(r"\b(?:сейчас|сегодня|теперь|в\s+данный\s+момент)\b")
PLAN = re.compile(r"\b(?:есть|сохраняют\w*|остал\w*)\s+ли\b.{0,55}\b(?:план\w*|намерен\w*)")
CONFIRMED = re.compile(r"\b(?:подтвердил\w*\s+(?:план\w*|намерен\w*)|возобновлен\w*\s+обсужден\w*|"
                       r"планируется\s+(?:построить|возвести|создать|открыть))\b")
CANCELLED = re.compile(r"\b(?:отказал\w*\s+от\s+(?:план\w*|иде\w*)|не\s+планиру\w*|отменил\w*\s+план\w*)\b")
COMPLETE = re.compile(r"\b(?:уже\s+закончил\w*|закончил\w*\s+ли|завершил\w*\s+ли|"
                     r"уже\s+завершил\w*|законч\w*\s+ли|заверш\w*\s+ли)\b")
PROGRESS = re.compile(r"\b(?:убран\w*|обработан\w*|завершен\w*|выполнен\w*|готовност\w*)\b")
FULL = re.compile(r"\b(?:полностью|на\s+100\s*%)\b")
PERCENT = re.compile(r"\b(\d{1,3})(?:[,.]\d+)?\s*(?:%|процент\w*)")
ALLOWED = re.compile(r"\b(?:можно\s+(?:купаться|искупаться)|купаться\s+(?:можно|безопасно|разрешено)|"
                     r"разрешен\w*\s+купани\w*|безопасн\w*\s+для\s+купани\w*)\b")
FORBIDDEN = re.compile(r"\b(?:купаться\s+(?:запрещено|опасно|нельзя)|не\s+(?:рекомендуется|разрешено)\s+купаться|"
                       r"купани\w*\s+запрещен\w*)\b")
TRAIL_OPEN = re.compile(r"\b(?:открыт\w*|доступн\w*|можно\s+посетить|работа\w*)\b")
TRAIL_CLOSED = re.compile(r"\b(?:закрыт\w*|недоступн\w*|нельзя\s+посетить)\b")
UNCERTAIN = re.compile(r"\b(?:если|может|возможно|надеются|планировали|планируется)\s+(?:\w+\s+){0,3}$")
NEGATED = re.compile(r"\b(?:не|вряд\s+ли)\s+(?:\w+\s+){0,2}$")
AUTHORITY = re.compile(r"роспотребнадзор|санитарн\w*\s+врач\w*|санитарн\w*\s+служб\w*")
LIST_HEADER = re.compile(r"список\s+(?:мест|водоем\w*|тех|разрешен\w*)|безопасн\w*\s+мест\w*|купани\w*\s+разрешено")
REGIONAL = re.compile(r"^\W{0,12}(?:в\s+области|а\s+также\s+в|также\s+есть\s+места|областн\w+\s+зон\w*)")
ACTIVITY = re.compile(r"^\s*(?:поднимал\w*|катал\w*|показывал\w*|пускал\w*)\s+ли\b")
ACTUAL_ACTION = re.compile(r"\b(?:поднимал\w*|подняли|катали|показали|проводил\w*|прошли|состоял\w*)\b")
PLANNED_ACTION = re.compile(r"\b(?:будут\s+проведен\w*|можно\s+будет|состоятся|планиру\w*|пройд\w*)\b")
LIST_ENTRY = re.compile(r"^\W{0,6}(?:озеро|пляж|оба\s+пляжа|водоем|пруд)\b")

INSTRUMENTS = {
    "token": re.compile(r"\bжетон\w*"),
    "cash": re.compile(r"\bналичн\w*|\bкупюр\w*"),
    "pass": re.compile(r"\bпроездн\w*|\bабонемент\w*"),
}
TRANSPORT = re.compile(r"\b(?:пройти|проехать|оплатить|платить|войти|заплатить)\b")
ACTIVE_METHOD = re.compile(r"(?:еще|пока)\s+не\s+выведен\w*\s+из\s+оборота|"
                           r"по-прежнему\s+(?:действу\w*|принима\w*|принимал\w*)|"
                           r"продолжа\w*\s+принимать|можно\s+(?:использовать|оплатить|проехать)")
ENDED_METHOD = re.compile(r"\b(?:больше\s+не\s+(?:принима\w*|действу\w*)|"
                          r"окончательно\s+выведен\w*\s+из\s+оборота|перестал\w*\s+принимать)\b")
MONTHS = "январ феврал март апрел ма июн июл август сентябр октябр ноябр декабр".split()
ASK_MONTH = re.compile(r"\bв\s+(?:(начале|середине|конце)\s+)?"
                       r"(январ\w*|феврал\w*|март\w*|апрел\w*|ма[йяе]|июн\w*|июл\w*|август\w*|"
                       r"сентябр\w*|октябр\w*|ноябр\w*|декабр\w*)\s+(20\d\d)\b")


def normalize(text):
    return text.lower().replace("ё", "е")


def topic(text):
    stemmed = {raw[:4] for raw in WORD.findall(text)} - {word[:4] for word in STOP}
    return {"подъ" if token in {"подн", "подъ"} else token for token in stemmed}


def transport_method(question):
    return next((pattern for pattern in INSTRUMENTS.values() if pattern.search(question)),None)


def mode(question):
    if TRANSPORT.search(question) and transport_method(question) and ASK_MONTH.search(question):
        return "instrument_state"
    if PLAN.search(question):
        return "confirmed_plans"
    if CURRENT.search(question) and "можно" in question and WATER.search(question):
        return "water_list"
    if CURRENT.search(question) and "можно" in question and TRAIL.search(question):
        return "trail_access"
    if ACTIVITY.search(question) and re.search(r"в\s+дни|во\s+время|на\s+праздник", question):
        return "planned_activity"
    if COMPLETE.search(question) and not re.search(r"в\s+(?:начале|конце|середине)\b",question):
        return "incomplete"
    return None


def affirmative(line, pattern):
    return any(not (NEGATED.search(line[max(0, hit.start()-48):hit.start()])
                    or UNCERTAIN.search(line[max(0, hit.start()-48):hit.start()]))
               for hit in pattern.finditer(line))


def claims(article, kind):
    lines = [line for line in SENTENCE.split(article) if line.strip()]
    authority = None
    for i, line in enumerate(lines):
        context = " ".join(lines[max(0, i-2):i+2])
        if kind == "water_list":
            if FORBIDDEN.search(line):
                authority = "no"
                yield "no", line, line, 0.08
            elif affirmative(line, ALLOWED):
                authority = "yes"
                yield "yes", line, line, 0.08
            elif authority and LIST_ENTRY.search(line):
                yield authority, line, line, 0.22
            elif len(line) > 160:
                authority = None
        elif kind == "trail_access":
            if not TRAIL.search(line):
                continue
            if TRAIL_CLOSED.search(line):
                yield "no", line, context, 0.10
            elif affirmative(line, TRAIL_OPEN):
                yield "yes", line, context, 0.10
        elif kind == "confirmed_plans":
            if CANCELLED.search(line):
                yield "no", line, context, 0.1
            if affirmative(line, CONFIRMED):
                yield "yes", line, context, 0.2
        elif kind == "planned_activity":
            if PLANNED_ACTION.search(line):
                yield "promised", line, context, 0.18
            elif affirmative(line, ACTUAL_ACTION):
                yield "yes", line, context, 0.10
        elif kind == "incomplete" and PROGRESS.search(line) and not FULL.search(line):
            quantities = [int(value) for value in PERCENT.findall(line)]
            if quantities and all(0 < value < 100 for value in quantities):
                yield "no", line, context, 0.15


def governed_water(text, ordered, posts, times, asked):
    subject = topic(text) - {"озер","купа","пруд","шосс","моск"}
    observations = []
    for pid in ordered:
        article = normalize(posts.at[pid, "text"])
        if (asked - times[pid]).days > 25 or not AUTHORITY.search(article) or not LIST_HEADER.search(article):
            continue
        lines = [line for line in SENTENCE.split(article) if line.strip()]
        city = []
        in_city = False
        for line in lines:
            if REGIONAL.search(line) and in_city:
                break
            if re.search(r"нижн\w*|водоем\w*|список", line):
                in_city = True
            if in_city and re.search(r"озеро|озера|пруд|пляж|район", line):
                city.append(line)
        if len(city) >= 4:
            matching = any(subject & topic(line) for line in city)
            observations.append((times[pid], matching, pid))
    known = [row for row in observations if row[1]]
    if not known:
        return None
    latest_positive = max(known)
    recent = [row for row in observations if row[0] > latest_positive[0] and not row[1]]
    if len({row[2] for row in recent}) >= 2:
        day, _, pid = max(recent)
        return "no", .63, day, pid
    day, _, pid = latest_positive
    return "yes", .63, day, pid


def instrument_state(text, ordered, posts, times):
    method = transport_method(text)
    target = ASK_MONTH.search(text)
    month = next(i for i,stem in enumerate(MONTHS,1) if target[2].startswith(stem))
    focus = date(int(target[3]),month,{"начале":5,"середине":15,"конце":25}.get(target[1],15))
    assertions = []
    city_metro = re.search(r"метро|метрополитен|подземк",text) is not None
    for pid in ordered:
        stamp = times[pid]
        if (focus - stamp).days not in range(100):
            continue
        article = normalize(posts.at[pid,"text"])
        if city_metro and not re.search(r"метро|метрополитен|подземк",article):
            continue
        lines = [line for line in SENTENCE.split(article) if line.strip()]
        for i,line in enumerate(lines):
            vicinity = " ".join(lines[max(0,i-1):i+1])
            if not method.search(vicinity):
                continue
            if ENDED_METHOD.search(line):
                assertions.append(("no",stamp,pid))
            elif ACTIVE_METHOD.search(line):
                assertions.append(("yes",stamp,pid))
    if not assertions:
        return None
    label, stamp, pid = max(assertions,key=lambda item:(item[1],item[0]=="no",-item[2]))
    return label,.51,stamp,pid


def choose(text, kind, ordered, posts, times, asked, local):
    if kind == "instrument_state":
        return instrument_state(text, ordered, posts, times) if local else None
    if kind == "water_list" and local:
        return governed_water(text, ordered, posts, times, asked)
    # Limit use of present-tense sentences to recent reports.
    horizon = 180 if kind == "confirmed_plans" else 45
    subject = topic(text)
    if kind == "water_list":
        subject -= {"озер","купа","пруд"}
    if not subject:
        return None
    articles = {pid: normalize(posts.at[pid, "text"]) for pid in ordered}
    frequency = Counter(word for article in articles.values() for word in topic(article) & subject)
    weights = {word: 1 + log((len(ordered)+1)/(frequency[word]+1)) for word in sorted(subject)}
    total = sum(weights.values())
    candidates = []
    for rank, pid in enumerate(ordered, 1):
        day = times[pid]
        if (asked-day).days > horizon:
            continue
        article = articles[pid]
        for label, line, nearby, bonus in claims(article, kind):
            core = topic(line) & subject
            if kind == "planned_activity" and not (core & topic(ACTIVITY.search(text)[0])):
                continue
            around = topic(nearby if local else article) & subject
            if not core and (local or not around):
                continue
            if kind in ("incomplete", "confirmed_plans", "planned_activity") and len(around) < 2:
                continue
            score = (sum(weights[w] for w in sorted(core)) + .42 * sum(weights[w] for w in sorted(around - core))) / total
            score += .08 / sqrt(rank) + bonus
            if score >= 0.19:
                candidates.append((label, round(score, 7), day, pid))
    if not candidates:
        return None
    if kind == "planned_activity":
        positives = [row for row in candidates if row[0] == "yes" and row[1] >= .34]
        if positives:
            candidates = positives
        else:
            candidates = [row for row in candidates if row[0] == "promised"]
            if not candidates or max(row[1] for row in candidates) < .55:
                return None
    peak = max(row[1] for row in candidates)
    close = [row for row in candidates if row[1] >= peak - .09]
    return max(close, key=lambda row: (row[2], row[1], -row[3]))


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def ranking(folder, checksum):
    file = next(p for p in INPUT.rglob("ranks.json") if p.parent.name == folder)
    data = file.read_bytes()
    assert sha256(data).hexdigest() == json.loads(file.with_name("metrics.json").read_bytes())[checksum]
    return json.loads(data)


def paired(old, new, groups):
    frame = pd.DataFrame(
        [(groups.at[k], row["w"], row["w"] * (new[k]["s"] - row["s"])) for k, row in old.items()],
        columns=["g","w","delta"],
    ).groupby("g").sum().to_numpy()
    idx = np.random.default_rng(42).integers(len(frame), size=(4000, len(frame)))
    w, delta = frame[idx].sum(axis=1).T
    return np.quantile(100 * delta / w, [.025,.975]).tolist()


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    story = next(INPUT.rglob("independent-story-ranks.json")).parent
    sys.path[:0] = [str(data), str(next(INPUT.rglob("split_by_ids.py")).parent)]
    import score
    import submission
    from split_by_ids import reader_folds

    dense = ranking("contrastive-retrieval", "sha256")
    background = ranking("local-window-retrieval", "ranks_sha256")
    archive = pd.concat([read(story / f"pool-followup{suffix}.csv") for suffix in ("-oof","")])
    train, test = [read(data / f"{part}.csv") for part in ("train","test")]
    groups = read(data / "train_groups.csv")["group"].loc[train.index]
    folds = reader_folds(train, groups, next(INPUT.rglob("four-ids-0.json")).parent)
    questions = pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id","date","text"]).set_index("post_id")
    dates = posts.date.astype(str).str[:10]
    times = {key: date.fromisoformat(value) for key,value in dates.items()}
    options = {name: {} for name in ("document_agreement","scoped_agreement","grouped")}
    diagnostic = {}
    kinds = Counter()
    for row in questions.itertuples():
        k = row.Index
        text = normalize(row.question)
        kind = mode(text) if row.answer_format == "yesno" else None
        if not kind:
            continue
        kinds["train" if k in train.index else "test",kind] += 1
        prior = list(map(int, archive.at[k,"evidence"].split()))
        views = [list(dict.fromkeys([*prior,*rank]))[:24]
                 for rank in (dense[k]["adapted"], background[k]["background"])]
        asked = date.fromisoformat(row.asked_at)
        assert all(times[p] <= asked for view in views for p in view)
        records = {}
        for arm, local in (("document_agreement",False),("scoped_agreement",True)):
            picks = [choose(text, kind, ids, posts, times, asked, local) for ids in views]
            records[arm] = picks
            a,b = picks
            if a and b and a[0] == b[0] and a[0] != archive.at[k,"answer"]:
                refs = list(dict.fromkeys([a[3],b[3],*prior]))[:5]
                options[arm][k] = (min(a[1],b[1]), dict(answer=a[0], evidence=refs))
        diagnostic[k] = dict(kind=kind, picks=records)
    raw = json.dumps(diagnostic, sort_keys=True, default=str).encode()
    (OUT/"candidates.json").write_bytes(raw)
    truth = {item["id"]: item for item in score.load_gold([str(data/"train.csv")])}
    old = {k: score.score_item(item, dict(answer=archive.at[k,"answer"], evidence=archive.at[k,"evidence"].split()))
           for k,item in truth.items()}
    full = options["scoped_agreement"]
    policies = []
    for fold, (fit, held) in enumerate([*folds, (np.arange(len(train)), None)]):
        fit_ids = train.index[fit]
        def gain(limit):
            accepted = [k for k in fit_ids if k in full and full[k][0] >= limit]
            if len({groups.at[k] for k in accepted}) < 3:
                return -100
            return sum(old[k]["w"] * (score.score_item(truth[k], full[k][1])["s"] - old[k]["s"])
                       for k in accepted)
        threshold = max((.19,.25,.35,.45,.55), key=gain)
        target = train.index[held] if held is not None else test.index
        take = [k for k in target if k in full and full[k][0] >= threshold] if gain(threshold)>0 else []
        options["grouped"].update({k: full[k] for k in take})
        policies.append(dict(fold=fold, threshold=threshold if gain(threshold)>0 else None, accepted=len(take)))
    report = {"scope": {f"{part}/{kind}": count for (part,kind),count in kinds.items()},
              "candidates_sha256": sha256(raw).hexdigest(), "policies": policies, "arms": {}}
    for arm, offered in {"archive": {}, **options}.items():
        frame = archive.copy()
        for k,(_, pred) in offered.items():
            frame.loc[k] = pred["answer"], " ".join(map(str,pred["evidence"]))
        after = {k: score.score_item(item, dict(answer=frame.at[k,"answer"], evidence=frame.at[k,"evidence"].split()))
                 for k,item in truth.items()}
        result = dict(score=score.total(list(after.values())), paired_group_ci=paired(old,after,groups), files={})
        for part, sub in (("train",train),("test",test)):
            pred = frame.loc[sub.index]
            path = OUT / f"{arm}-{part}.csv"
            pred.to_csv(path)
            parsed = submission.read_csv(path, ["qid","answer","evidence"], exact=True)
            assert not submission.validate_rows(parsed, submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            assert all(dates.at[int(pid)] <= sub.at[k,"asked_at"] for k,refs in pred.evidence.items() for pid in refs.split())
            result["files"][part] = dict(sha256=sha256(path.read_bytes()).hexdigest(),
                                         changed=int(pred.ne(archive.loc[sub.index]).any(axis=1).sum()))
        report["arms"][arm] = result
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report, flush=True)


if __name__ == "__main__":
    run()

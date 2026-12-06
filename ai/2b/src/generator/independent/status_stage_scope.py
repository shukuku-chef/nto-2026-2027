"""Resolve a status from a statement about the requested stage and object."""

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

from status_schedule_changes import read, ranking, normalize, paired, STEM

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/status-stage-alias")
WORD = re.compile(r"[а-яa-z0-9]{3,}")
SENTENCE = re.compile(r"(?<=[.!?…])\s+|\n+")
STOP = set(
    "каков какой статус сейчас уже еще обещали собирались планировали что этот эта "
    "тот она они того куда когда пока нынешним этой теперь которые которую "
    "только просто разве вообще после конца все себя тогда перед просто этом "
    "знаем того было остаются временный нынешний наконец значит".split()
)
GROUPS = (
    ("heating", r"отоплен|тепло|батаре"),
    ("housing", r"квартир|многоквартир|жилой\s+дом|жилых\s+дом"),
    ("festival", r"фестивал|праздник|слет|гулян|фиест"),
    ("balloon", r"воздухоплав|аэростат|воздушн\w*\s+шар"),
    ("cash", r"наличн|купюр"),
    ("transit", r"транспорт|кондуктор|общественн\w*\s+проезд"),
    ("fire", r"пожар|горит|горел|горевш|возгоран"),
    ("waste", r"мусор|отход|полигон\s+тбо|свалк"),
    ("medical_site", r"стент|сосудист|ангиограф|эндоваскуляр"),
    ("milestone", r"капремонт|ремонт|благоустрой"),
    ("building", r"строительств|строится|достро|строят"),
    ("square", r"площад[ьиью]|площад\w*\s+(?:перед|у)"),
    ("store", r"универмаг|торгов\w*\s+центр"),
    ("park", r"парк\w*|городск\w*\s+сад"),
    ("house", r"дом\w*"),
    ("recycling", r"переработк|экотехнопарк|вторсырье"),
    ("chess", r"шахмат|корол\w*\s+и\s+пеш"),
    ("bypass", r"объезд\w*|в\s+обход|обходн\w*\s+дорог"),
    ("transit_passage", r"тоннел|переход"),
)
PERCENT = re.compile(r"\b(\d{1,3})(?:[,.]\d+)?\s*(?:%|процент\w*)")
ACTUAL_HEAT = re.compile(r"тепло\s+уже\s+(?:поступил\w*|подан\w*)|(?:дали|подали)\s+тепло")
IN_SERVICE = re.compile(r"\b(?:открыли|открыт\w*|введен\w*\s+в\s+эксплуатацию|заработал\w*)\b")
FINISH = re.compile(r"\b(?:завершен[оыа]?|завершили|завершил[ао]сь|завершился|законч(?:или|ен[оыа]?|ился|илась|илось)|достроили|доделали|"
                    r"полностью\s+готов\w*|готово\s+на\s+100\s*%)\b")
IN_PROGRESS = re.compile(r"\b(?:продолжа\w*|строится|идет\s+полным\s+ходом|"
                         r"идут\s+работы|ведутся\s+работы|установлены\s+колонны)\b")
FUTURE = re.compile(r"\b(?:планиру\w*|буд(?:ет|ут)|построят|благоустроят|"
                    r"завершат|обещают|должн\w*|проведут)\b")
DELAY = re.compile(r"перенос\w*|перенес\w*|отлож\w*|сдвин\w*|поменял\w*\s+дни|"
                   r"нов\w*\s+(?:дат\w*|срок\w*)|скорректир\w*")
SCHEDULE = re.compile(r"\d{1,2}\s*(?:[-–—]\s*\d{1,2}\s*)?(?:январ|феврал|март|апрел|мая|июн|июл|август|сентябр|октябр|ноябр|декабр)\w*|до\s+конца\s+\w+")
ACTUAL_EVENT = re.compile(r"\b(?:вчера|сегодня)\b.{0,60}\b(?:прошел|прошли|можно\s+было\s+увидеть)|"
                           r"предпоследн\w*\s+пол[её]т\w*|состоял\w*|фестиваль\s+завершил\w*")
EVENT_OFF = re.compile(r"фестивал\w*\s+отменен\w*|отменил\w*\s+фестивал\w*|не\s+(?:состоится|пройдет)|"
                        r"решени\w*\s+в\s+этом\s+году\s+фестивал\w*\s+не\s+проводить")
EVENT_RESUMED = re.compile(r"все[-\s]+(?:же|таки)\s+(?:пройдет|состоится)|фестивал\w*\s+все-таки\s+быть")
CASH_SWITCH = re.compile(r"\b(?:отмен\w*|отказ\w*|прекращени\w*)\b")
CASH_MORE = re.compile(r"переходн\w*\s+период\w*|действова\w*\s+до|пока\s+принима\w*")
FIRE_OUT = re.compile(r"полн\w*\s+ликвидирован\w*|ликвидирован\w*\s+в\s+полн\w*\s+объем\w*|"
                      r"полностью\s+потуш\w*")
NEGATION = re.compile(r"\b(?:не|может|если|должн\w*|планиру\w*|ожида\w*|почти|практически)\b(?:\s+\w+){0,3}\s*$")
TOPIC_GROUPS = [(name,re.compile(pattern)) for name,pattern in GROUPS]


MONTHS = "январ феврал март апрел ма июн июл август сентябр октябр ноябр декабр".split()
END_DAY = re.compile(r"\b(?:по|до|[-–—])\s*(\d{1,2})\s+"
                     r"(январ\w*|феврал\w*|март\w*|апрел\w*|ма[йяе]|июн\w*|июл\w*|август\w*|"
                     r"сентябр\w*|октябр\w*|ноябр\w*|декабр\w*)")


def phase_end(article, published):
    marks = []
    for line in SENTENCE.split(article[:1000]):
        if not re.search(r"фестивал|фиест|полет|аэростат", line):
            continue
        for match in END_DAY.finditer(line):
            month = next(i for i,stem in enumerate(MONTHS,1) if match[2].startswith(stem))
            try:
                value = date(published.year,month,int(match[1]))
            except ValueError:
                continue
            if abs((value-published).days)<=45:
                marks.append(value)
    return max(marks,default=None)

CAPITAL = re.compile(r"\b[А-ЯЁ][а-яё]{4,}\b")
RD_DATE = re.compile(r"на\s+(?:январ|феврал|март|апрел|май|июн|июл|август|сентябр|октябр|ноябр|декабр)\w*|"
                     r"нов\w*\s+срок|срок\w*\s+вновь")
WORK_OPEN = re.compile(r"открыт\w*\s+после\s+благоустройств\w*|вновь\s+открыт\w*|"
                       r"открыл\w*\s+после\s+ремонт\w*")

def named_topics(text):
    return {name for name, pattern in TOPIC_GROUPS if pattern.search(text)}


def topic(text):
    return {STEM(word) for word in WORD.findall(text) if word not in STOP} | named_topics(text)


def mode(question):
    tags = named_topics(question)
    if {"heating","housing"} <= tags and re.search(r"уже|дали|поступил",question):
        return "heating"
    if {"cash","transit"} <= tags and CASH_SWITCH.search(question):
        return "cash"
    if "festival" in tags and "balloon" in tags:
        return "balloon"
    if "festival" in tags and re.search(r"состоится|пройдет|отмен|перен",question):
        return "festival"
    if {"fire","waste"} <= tags and re.search(r"потуш|ликвидир",question):
        return "fire"
    if "medical_site" in tags and re.search(r"открыт|площадк",question):
        return "medicine"
    if "bypass" in tags and re.search(r"запуск|открыт|машин",question):
        return "road"
    if re.search(r"достро|додела|довел\w*\s+до\s+конца|готова",question) and not re.search(r"процент|на\s+\d+\s*%",question):
        return "work"
    return None


def affirmative(line, pattern):
    return any(not NEGATION.search(line[max(0, hit.start()-50):hit.start()]) for hit in pattern.finditer(line))


def statements(article, kind):
    lines = [text for text in SENTENCE.split(article) if text.strip()]
    heat = False
    full = named_topics(article)
    for i, line in enumerate(lines):
        around = " ".join(lines[max(0,i-2):i+2])
        tags = named_topics(around)
        if kind == "heating":
            if ACTUAL_HEAT.search(line):
                heat = True
            if heat and "housing" in named_topics(line) and PERCENT.search(line):
                yield "done", line, around + " подали тепло", .30
                heat = False
        elif kind == "cash" and {"cash","transit"} <= tags:
            if (CASH_SWITCH.search(around) and DELAY.search(line) and SCHEDULE.search(around)):
                yield "postponed", line, around, .27
            elif CASH_MORE.search(line) and SCHEDULE.search(around) and CASH_SWITCH.search(around):
                yield "postponed", line, around, .15
        elif kind in ("balloon","festival"):
            if "festival" not in tags and "balloon" not in tags:
                continue
            if kind == "balloon" and "balloon" not in tags and "balloon" not in full and not ("festival" in tags and "полет" in around):
                continue
            if DELAY.search(line) and SCHEDULE.search(around):
                yield "postponed", line, around, .23
            if EVENT_OFF.search(line):
                yield ("postponed" if DELAY.search(around) and SCHEDULE.search(around) else "cancelled"), line, around, .20
            if EVENT_RESUMED.search(line) and SCHEDULE.search(around):
                yield "promised", line, around, .29
            if affirmative(line,ACTUAL_EVENT):
                yield "done", line, around, .18
        elif kind == "fire" and {"fire","waste"} <= tags and affirmative(line,FIRE_OUT):
            yield "done", line, around, .31
        elif kind == "road" and "bypass" in tags and DELAY.search(line) and RD_DATE.search(around):
            yield "postponed", line, around, .29
        elif kind == "medicine" and "medical_site" in tags and affirmative(line,IN_SERVICE):
            yield "done", line, around, .21
        elif kind == "work" and ("milestone" in tags or "building" in tags):
            if "chess" in full and "park" in full and affirmative(line,WORK_OPEN):
                yield "done", line, article[:1050], .30
            values = [int(n) for n in PERCENT.findall(line)]
            if affirmative(line,FINISH) and not any(0 < n < 100 for n in values):
                yield "done", line, around, .20
            if (IN_PROGRESS.search(line) or FUTURE.search(line) or any(0 < n < 100 for n in values)):
                yield "promised", line, around, .12


def enrich(kind, text, view, posts, times, asked, index):
    tags = named_topics(text)
    if kind=="work" and {"chess","park"} <= tags:
        target = index["park"]
        score = lambda p: (len(topic(normalize(posts.at[p,"text"])) & topic(text)),
                           times[p].toordinal(),-p)
    elif kind=="road":
        known = Counter(
            stem for pid in view[:9] for stem in {STEM(w.lower().replace("ё","е"))
                                                for w in CAPITAL.findall(posts.at[pid,"text"][:670])}
        )
        shared = {stem for stem,n in known.items() if n>=2}
        if not shared:
            return view
        target = index["road"]
        def score(pid):
            got = topic(normalize(posts.at[pid,"text"])) & shared
            return len(got),times[pid].toordinal(),-pid
    else:
        return view
    recent = [p for p in target if 0 <= (asked-times[p]).days <= (55 if kind=="road" else 85)]
    chosen = sorted(recent,key=score,reverse=True)[:8]
    if kind=="road":
        chosen = [p for p in chosen if score(p)[0]>0]
    return list(dict.fromkeys([*view[:16], *chosen, *view]))[:24]


def choose(text, kind, ordered, posts, times, asked, scoped):
    terms = topic(text)
    requested_sites = named_topics(text) & {"square","store","park","house","recycling","transit_passage"}
    docs = {p:normalize(posts.at[p,"text"]) for p in ordered}
    frequency = Counter(w for body in docs.values() for w in topic(body) & terms)
    weights = {word:1 + log((len(docs)+1)/(frequency[word]+1)) for word in sorted(terms)}
    total = max(1,sum(weights.values()))
    offers = []
    for rank,pid in enumerate(ordered,1):
        day = times[pid]
        if (asked-day).days > (320 if kind=="work" else 45):
            continue
        article = docs[pid]
        end_day = phase_end(article,day) if kind=="balloon" else None
        for label,line,near,bonus in statements(article,kind):
            if label=="postponed" and end_day and end_day<asked:
                continue
            direct = topic(line) & terms
            window = near if scoped else article
            wide = topic(window) & terms
            same_site = requested_sites <= named_topics(window)
            active_balloon = kind=="balloon" and ({"balloon"} & wide or "festival" in wide and "полет" in window)
            if scoped and kind=="work" and not same_site:
                continue
            if len(wide) < 2 and not active_balloon:
                continue
            if scoped and not direct and kind not in ("heating","balloon","festival"):
                continue
            evidence = (sum(weights[w] for w in sorted(direct)) +
                        .52 * sum(weights[w] for w in sorted(wide - direct))) / total
            value = evidence + bonus + .10 / sqrt(rank)
            if scoped and kind=="balloon" and active_balloon:
                value += .08
            if value >= .25:
                offers.append((label,round(value,7),day,pid))
    if not offers:
        return None
    peak = max(item[1] for item in offers)
    strong = [item for item in offers if item[1] >= peak - .15]
    return max(strong,key=lambda x:(x[2],x[1],-x[3]))


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    story = next(INPUT.rglob("independent-story-ranks.json")).parent
    sys.path[:0] = [str(data), str(next(INPUT.rglob("split_by_ids.py")).parent)]
    import score
    import submission
    from split_by_ids import reader_folds

    first = ranking("contrastive-retrieval","sha256")
    second = ranking("local-window-retrieval","ranks_sha256")
    archive = pd.concat([read(story/f"pool-followup{suffix}.csv") for suffix in ("-oof","")])
    train,test = [read(data/f"{part}.csv") for part in ("train","test")]
    groups = read(data/"train_groups.csv")["group"].loc[train.index]
    folds = reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    questions = pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    posts = pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    dates = posts.date.astype(str).str[:10]
    times = {key:date.fromisoformat(day) for key,day in dates.items()}
    special = {"park": [], "road": []}
    for pid, raw in posts.text.items():
        article = normalize(raw)
        if "шахмат" in article and "парк" in article and WORK_OPEN.search(article):
            special["park"].append(pid)
        if re.search(r"объезд|в обход",article) and DELAY.search(article) and RD_DATE.search(article):
            special["road"].append(pid)
    scopes = Counter()
    records = {}
    balloon_posts = []
    for pid, raw_article in posts.text.items():
        article = normalize(raw_article)
        if re.search(r"воздухоплав|аэростат|воздушн\w*\s+шар|фиест",article[:1000]):
            if DELAY.search(article) or ACTUAL_EVENT.search(article):
                balloon_posts.append(pid)
    arms = {name:{} for name in ("document","scoped","grouped")}
    for row in questions.itertuples():
        k = row.Index
        text = normalize(row.question)
        kind = mode(text) if row.answer_format=="status" else None
        if not kind:
            continue
        scopes["train" if k in train.index else "test",kind] += 1
        prior = list(map(int,archive.at[k,"evidence"].split()))
        views = [list(dict.fromkeys([*prior,*rank]))[:24]
                 for rank in (first[k]["adapted"],second[k]["background"])]
        asked = date.fromisoformat(row.asked_at)
        if kind=="balloon":
            additional = [pid for pid in balloon_posts if 0 <= (asked-times[pid]).days <= 12]
            matches = topic(text)
            additional.sort(key=lambda pid:(-len(topic(normalize(posts.at[pid,"text"])) & matches),
                                            -times[pid].toordinal(), pid))
            views = [list(dict.fromkeys([*view[:16], *additional[:8], *view]))[:24] for view in views]
        views = [enrich(kind,text,v,posts,times,asked,special) for v in views]
        assert all(times[p]<=asked for v in views for p in v)
        records[k] = {"kind":kind}
        for name,scope in (("document",False),("scoped",True)):
            picks = [choose(text,kind,view,posts,times,asked,scope) for view in views]
            records[k][name] = picks
            a,b = picks
            if a and b and a[0]==b[0] and a[0]!=archive.at[k,"answer"]:
                refs = list(dict.fromkeys([a[3],b[3],*prior]))[:5]
                arms[name][k] = (min(a[1],b[1]),dict(answer=a[0],evidence=refs))
    file = OUT/"candidates.json"
    file.write_text(json.dumps(records,default=str,sort_keys=True))
    truth = {item["id"]:item for item in score.load_gold([str(data/"train.csv")])}
    old = {k:score.score_item(item,dict(answer=archive.at[k,"answer"],evidence=archive.at[k,"evidence"].split()))
           for k,item in truth.items()}
    thresholds = (.25,.32,.4,.48,.56)
    policies = []
    offers = arms["scoped"]
    for fold,(fit,held) in enumerate([*folds,(np.arange(len(train)),None)]):
        fitting = train.index[fit]
        def gain(limit):
            accepted = [k for k in fitting if k in offers and offers[k][0]>=limit]
            if len({groups.at[k] for k in accepted})<3:
                return -100.
            return sum(old[k]["w"]*(score.score_item(truth[k], offers[k][1])["s"]-old[k]["s"]) for k in accepted)
        threshold = max(thresholds,key=gain)
        target = train.index[held] if held is not None else test.index
        take = [k for k in target if k in offers and offers[k][0]>=threshold] if gain(threshold)>0 else []
        arms["grouped"].update({k:offers[k] for k in take})
        policies.append(dict(fold=fold,threshold=threshold if gain(threshold)>0 else None,accepted=len(take)))
    report = {"scope":{f"{part}/{kind}":count for (part,kind),count in scopes.items()},
              "candidates_sha256":sha256(file.read_bytes()).hexdigest(),"policies":policies,"arms":{}}
    for arm,updates in {"archive":{},**arms}.items():
        frame = archive.copy()
        for k,(_,pred) in updates.items():
            frame.loc[k] = pred["answer"]," ".join(map(str,pred["evidence"]))
        new = {k:score.score_item(item,dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split()))
               for k,item in truth.items()}
        result = dict(score=score.total(list(new.values())),paired_group_ci=paired(old,new,groups),files={})
        for part,sub in (("train",train),("test",test)):
            pred = frame.loc[sub.index]
            path = OUT/f"{arm}-{part}.csv"
            pred.to_csv(path)
            parsed = submission.read_csv(path,["qid","answer","evidence"],exact=True)
            assert not submission.validate_rows(parsed,submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            assert all(dates.at[int(pid)]<=sub.at[k,"asked_at"] for k,refs in pred.evidence.items() for pid in refs.split())
            result["files"][part] = dict(sha256=sha256(path.read_bytes()).hexdigest(),
                                         changed=int(pred.ne(archive.loc[sub.index]).any(axis=1).sum()))
        report["arms"][arm] = result
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    run()

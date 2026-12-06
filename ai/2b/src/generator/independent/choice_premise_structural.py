"""Verify a choice option that corrects a false date or policy premise."""

from calendar import monthrange
from collections import Counter
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import pandas as pd


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/choice-premise-structural")
MONTHS = ("январ","феврал","март","апрел","ма[йяе]","июн","июл","август","сентябр","октябр","ноябр","декабр")
MONTH = "(?:"+"|".join(s+r"\w*" for s in MONTHS)+")"
PARTIAL = re.compile(rf"\bс\s+(\d{{1,2}})\s*(?:по|до|[-–—])\s*(\d{{1,2}})\s+({MONTH})")
DEADLINE = re.compile(rf"\bдо\s+(\d{{1,2}})\s+({MONTH})")
FULL_MONTH = re.compile(rf"\b(?:весь|всю|целый)\s+({MONTH})")
YEAR = re.compile(r"\b(20\d\d)\b")
OPEN = re.compile(r"\b(?:открыл(?:ся|ась|ось|и)|состоял(?:ось|ся)\s+(?:торжественное\s+)?открытие|запустили)\b")
FIRST = re.compile(r"историческ|торжественн|впервые|в\s+первый\s+раз")
REOPEN = re.compile(r"вновь|снова|повторн|возобнов")
OFFICIAL_OPEN = re.compile(r"\bофициально\s+открыт[аоы]?\b")
FIRST_SERVICE = re.compile(r"(?:\b(?:уже\s+сегодня|теперь)\b|\bс\s+сегодняшн\w*\s+дня\b)")
CASH = re.compile(r"налич\w*")
CASH_STOP = re.compile(r"перестал\w*\s+(?:брать|принимать)|прекратил\w*\s+(?:брать|принимать)|отказ\w*\s+от\s+налич")
CASH_STAYS = re.compile(r"переходн\w*\s+период|откладыва\w*|отложил\w*|будет\s+действоват\w*|продолж\w*\s+принимат")
TRANSIT = re.compile(r"транспорт|проезд|маршрут|автобус|троллейбус|трамва|метро|вагон|фуникулер|канатн")
RIDE = re.compile(r"вагончик|фуникулер")
ROUTES = re.compile(r"\b(?:лини\w*|маршрут\w*)\s+((?:\d{1,3}\s*(?:,|и)\s*)+\d{1,3})")
WORD = re.compile(r"[а-яa-z]{4,}")
STOP = set("после месяц начал поезд сколь первом почему прежн должн объяв обычн случа месяц лини маршру нижег годах даты году дате было".split())
TIME_SLOT = re.compile(r"\b(?:в|к|на|ровно)\s+([01]?\d|2[0-3])[:.]([0-5]\d)\b")


def norm(text):
    return text.lower().replace("ё","е").replace("−","-").replace("‑","-")


def words(text):
    return {t[:5] for t in WORD.findall(text)} - STOP


def month(stem):
    return next(i for i,pat in enumerate(MONTHS,1) if re.match(pat,stem))


def read(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid",verify_integrity=True)


def checked_ranks(folder, key):
    path=next(p for p in INPUT.rglob("ranks.json") if p.parent.name==folder)
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==json.loads(path.with_name("metrics.json").read_bytes())[key]
    return json.loads(raw)


def premise(row, use_schedule=False):
    q=norm(row.question)
    full=FULL_MONTH.search(q)
    years={int(v) for v in YEAR.findall(q)}
    choices={}
    for text in json.loads(row.options):
        match=re.fullmatch(r"([a-d])\)\s*(.*)",text,re.S)
        if not match:
            continue
        letter,option=match[1],norm(match[2])
        choices[letter]=words(option)
        span=PARTIAL.search(option)
        if full and span and ("предпосылка невер" in option or re.search(r"не\s+(?:весь|всю)",option)):
            lo,hi=int(span[1]),int(span[2])
            mo=month(full[1])
            year=next(iter(years)) if len(years)==1 else date.fromisoformat(row.asked_at).year
            if mo==month(span[3]) and 1<=lo<=hi<=monthrange(year,mo)[1] and (lo,hi)!=(1,monthrange(year,mo)[1]):
                routes=ROUTES.search(q)
                return "shorter_range",letter,(lo,hi,mo,set(re.findall(r"\d+",routes[1])) if routes else set())
        if len(years)==1 and re.search(r"запуск|открыт",q) and re.search(r"не\s+(?:запускал|открывал)",option):
            option_years={int(v) for v in YEAR.findall(option)}
            new=option_years-years
            if years<=option_years and len(new)==1:
                token=re.search(MONTH,option[option.find(":")+1:])
                return "year",letter,(next(iter(new)),month(token[0]) if token else None)
        end=DEADLINE.search(option)
        if end and CASH.search(q) and CASH_STOP.search(q) and TRANSIT.search(q) and CASH.search(option) and CASH_STAYS.search(option):
            return "cash",letter,(int(end[1]),month(end[2]))
    clocks={(int(m[1]),int(m[2])) for m in TIME_SLOT.finditer(q)}
    if use_schedule and len(clocks)==1 and len(choices)==4 and all(choices.values()):
        return "schedule",None,(next(iter(clocks)),choices)


def supports(proposal, question, text, published, asked, allow_official=False):
    kind,_,args=proposal
    article=norm(text)
    q=norm(question)
    shared=words(q)&words(article)
    if kind=="shorter_range":
        lo,hi,mo,routes=args
        for m in PARTIAL.finditer(article):
            if (int(m[1]),int(m[2]),month(m[3]))!=(lo,hi,mo):
                continue
            around=article[max(0,m.start()-420):m.end()+420]
            close=words(q)&words(around)
            numbers=set(re.findall(r"\b\d{1,3}\b",around))
            if routes and routes<=numbers and TRANSIT.search(around) or not routes and len(close)>=2:
                return True
    elif kind=="year":
        year,mo=args
        if published.year!=year or mo is not None and published.month!=mo:
            return False
        if not (len(shared)>=2 or len(shared)>=1 and RIDE.search(q) and RIDE.search(article)):
            return False
        for m in OPEN.finditer(article):
            local=article[max(0,m.start()-95):m.end()+100]
            if FIRST.search(local) and not REOPEN.search(local):
                return True
        if allow_official:
            for m in OFFICIAL_OPEN.finditer(article):
                local=article[max(0,m.start()-95):m.end()+135]
                if FIRST_SERVICE.search(local) and not REOPEN.search(local):
                    return True
    elif kind=="cash" and (asked-published).days<=150 and TRANSIT.search(article):
        for m in DEADLINE.finditer(article):
            if (int(m[1]),month(m[2]))!=args:
                continue
            local=article[max(0,m.start()-170):m.end()+140]
            if CASH.search(local) and CASH_STAYS.search(local):
                return True
    return False


def schedule_answer(target, choices, text):
    article=norm(text)
    slots=list(TIME_SLOT.finditer(article))
    found={}
    for i,m in enumerate(slots):
        bound=slots[i+1].start() if i+1<len(slots) else len(article)
        excerpt=article[m.end():min(bound,m.end()+120)]
        label_words=words(re.split(r"[.!?;\n]",excerpt,1)[0])
        options=[label for label,tokens in choices.items() if tokens<=label_words]
        if len(options)==1:
            found.setdefault((int(m[1]),int(m[2])),set()).add(options[0])
    matched=found.get(target,set())
    return next(iter(matched)) if len(matched)==1 and len(set().union(*found.values()))>=2 else None


def run(use_schedule=False,use_year_tail=False):
    output=OUT.with_name("choice-premise-and-schedule") if use_schedule else OUT
    if use_year_tail:
        assert use_schedule
        output=OUT.with_name("choice-premise-retrieval")
    output.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    sys.path.insert(0,str(data))
    import score,submission

    dense=checked_ranks("contrastive-retrieval","sha256")
    background=checked_ranks("local-window-retrieval","ranks_sha256")
    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    q=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    base=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    days={p:date.fromisoformat(str(d)[:10]) for p,d in posts.date.items()}
    fields=("dense","adapted","background")
    modes=(*fields,"agreed","year_tail") if use_year_tail else (*fields,"agreed")
    arms={f:base.copy() for f in modes}
    outcomes={}
    scope=Counter()
    for row in q.itertuples():
        if row.answer_format!="choice" or not (proposed:=premise(row,use_schedule)):
            continue
        k=row.Index
        kind,answer,_=proposed
        scope[("train" if k in train.index else "test",kind)]+=1
        asked=date.fromisoformat(row.asked_at)
        views={"dense":dense[k]["dense"],"adapted":dense[k]["adapted"],"background":background[k]["background"]}
        result={}
        for name,ids in views.items():
            assert all(days[p]<=asked for p in ids[:24])
            if kind=="schedule":
                votes={}
                for p in ids[:24]:
                    letter=schedule_answer(*proposed[2],posts.at[p,"text"])
                    if letter:
                        votes.setdefault(letter,[]).append(p)
                result[name]=None
                if len(votes)==1:
                    label,proof=next(iter(votes.items()))
                    result[name]=[label,proof[:2]]
            else:
                proof=[p for p in ids[:24] if supports(proposed,row.question,posts.at[p,"text"],days[p],asked)]
                result[name]=[answer,proof[:2]] if proof else None
        both=[result[v] for v in ("adapted","background") if result[v]]
        result["agreed"]=None
        if len(both)==2 and both[0][0]==both[1][0]:
            proof=list(dict.fromkeys([*both[0][1],*both[1][1]]))[:2]
            result["agreed"]=[both[0][0],proof]
        if use_year_tail:
            result["year_tail"]=result["agreed"]
            if kind=="year":
                yr,mo=proposed[2]
                votes=[]
                for name in ("adapted","background"):
                    ids=views[name]
                    late=[p for p in ids[12:48] if days[p].year==yr and (mo is None or days[p].month==mo)]
                    selected=list(dict.fromkeys([*ids[:12],*late,*ids]))[:24]
                    assert len(selected)==len(set(selected))==24 and all(days[p]<=asked for p in selected)
                    votes.append([p for p in selected if supports(proposed,row.question,posts.at[p,"text"],
                                                                  days[p],asked,allow_official=True)])
                if all(votes):
                    result["year_tail"]=[answer,list(dict.fromkeys([*votes[0],*votes[1]]))[:2]]
        outcomes[k]=dict(kind=kind,options=result)
        for name,offer in result.items():
            if offer:
                value,proof=offer
                refs=list(dict.fromkeys([*map(str,proof),*base.at[k,"evidence"].split()]))[:5]
                arms[name].loc[k]=value," ".join(refs)
    raw=json.dumps(outcomes,sort_keys=True).encode()
    (output/"candidates.json").write_bytes(raw)
    gold={g["id"]:g for g in score.load_gold([str(data/"train.csv")])}
    report={"scope":{f"{part}/{kind}":count for (part,kind),count in scope.items()},
            "candidates_sha256":sha256(raw).hexdigest(),"arms":{}}
    for name,frame in {"archive":base,**arms}.items():
        files={}
        for part,questions in (("train",train),("test",test)):
            sub=frame.loc[questions.index]
            path=output/f"{name}-{part}.csv"
            sub.to_csv(path)
            assert all(days[int(p)]<=date.fromisoformat(questions.at[k,"asked_at"]) for k,ev in sub.evidence.items() for p in ev.split())
            assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            if part=="test":
                assert sub.index.equals(read(data/"sample_submission.csv").index)
            files[part]=dict(changes=int(sub.ne(base.loc[questions.index]).any(axis=1).sum()),
                             sha256=sha256(path.read_bytes()).hexdigest())
        scores=[score.score_item(g,dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split()))
                for k,g in gold.items()]
        report["arms"][name]=dict(S=score.total(scores),files=files)
    (output/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    run()

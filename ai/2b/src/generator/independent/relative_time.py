"""Recover calendar answers from an explicit relative-time phrase in the archive."""
from calendar import monthrange
from collections import Counter, defaultdict
from datetime import date, timedelta
from hashlib import sha256
import json
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from nto_independent_numeric import CONTENT, DATA, ASSETS, grade, read, reader_folds, score, submission
from compact_pointer import events
from quantities import dates as date_mentions


OUT = CONTENT / "relative-time"
TEMPORAL = re.compile(r"прош|отдел|между|после|перед|спустя|раньше|позже|длил|с момента|занял|срок")
TWO_REPORTS = re.compile(r"между .*публикац.* и .*публикац|между .*сообщен.* и .*сообщен")
TIME = {
    "дни":"days", "день":"days", "дней":"days", "дня":"days", "сутки":"days", "суток":"days", "days":"days",
    "неделя":"weeks", "недели":"weeks", "недель":"weeks", "weeks":"weeks",
    "месяц":"months", "месяцы":"months", "месяцев":"months", "месяца":"months", "months":"months",
    "год":"years", "годы":"years", "года":"years", "лет":"years", "years":"years",
}
WRITTEN = {"один":1,"одну":1,"одна":1,"два":2,"две":2,"три":3,"четыре":4,"пять":5,"шесть":6,
           "семь":7,"восемь":8,"девять":9,"десять":10,"пару":2,"полтора":1.5,"полторы":1.5}
AMOUNT = r"\d{1,3}(?:[.,]\d+)?|"+"|".join(WRITTEN)
SPAN = r"день|дня|дней|сутки|суток|неделю|недели|недель|месяц|месяца|месяцев|год|года|лет"
PHRASES = [re.compile(s) for s in (
    rf"\b(?P<direction>через|спустя)\s+(?:(?P<num>{AMOUNT})\s+)?(?P<unit>{SPAN})\b",
    rf"\b(?P<num>{AMOUNT})\s+(?P<unit>{SPAN})\s+(?P<direction>спустя|позже|назад|раньше)\b",
    r"\bна\s+(?P<direction>следующий|предыдущий)\s+(?P<unit>день)\b",
)]
SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
IGNORE = set("что как это этот эта эти его ее они для была было были или при где когда сколько какой какая какие уже между если имеет есть над еще нет так тех тот том кто оба году года день дни дней месяц месяцев лет время после перед спустя через позже раньше событие прошло происходило момент известие новость сообщение публикация какой впервые".split())
MATCH = re.compile(r"[а-яa-z0-9]{3,}")


def stems(text):
    return {w[:5] for w in MATCH.findall(text.lower().replace("ё","е")) if w not in IGNORE}


def unit_of(raw):
    raw = raw.strip().lower().replace("ё","е")
    return "weeks" if raw=="неделю" else TIME.get(raw)


def add_offset(day, amount, unit):
    if unit in ("days","weeks"):
        delta = amount*(7 if unit=="weeks" else 1)
        return day+timedelta(days=int(delta)) if delta==int(delta) else None
    delta = amount*(12 if unit=="years" else 1)
    if delta!=int(delta):
        return None
    total = day.year*12+day.month-1+int(delta)
    year,month = divmod(total,12)
    return date(year,month+1,min(day.day,monthrange(year,month+1)[1]))


def convert(amount, measured, target):
    calendar = {"months":1,"years":12}
    days = {"days":1,"weeks":7}
    for units in (days,calendar):
        if measured in units and target in units:
            value = amount*units[measured]/units[target]
            if value==int(value):
                return str(int(value))
    return None


def elapsed(a,b,unit):
    if a>b:
        a,b = b,a
    if unit in ("days","weeks"):
        days = (b-a).days
        return days if unit=="days" else days//7
    months = (b.year-a.year)*12+b.month-a.month-(b.day<a.day)
    return months if unit=="months" else months//12


def scan(text, pub):
    """Keep the local contexts on both sides of each temporal relation."""
    lines = [s for s in SENTENCES.split(text.lower().replace("ё","е")) if s.strip()]
    for i,line in enumerate(lines):
        before = lines[i-1] if i>0 else ""
        after = lines[i+1] if i+1<len(lines) else ""
        local = before[-190:]+" "+line+" "+after[:180]
        for pattern in PHRASES:
            for m in pattern.finditer(line):
                direction = m["direction"]
                if direction=="спустя" and m.start()>0 and re.search(r"\d\s*$",line[:m.start()]):
                    continue
                raw = m.groupdict().get("num") or "один"
                count = WRITTEN.get(raw)
                if count is None:
                    count = float(raw.replace(",","."))
                sign = -1 if direction in ("назад","раньше","предыдущий") else 1
                unit = unit_of(m["unit"])
                if unit is None or count <= 0:
                    continue
                left = before[-150:]+" "+line[max(0,m.start()-170):m.start()]
                right = line[m.end():m.end()+165]+" "+after[:80]
                # Only one explicit antecedent date may anchor a relative date.
                explicit = {(d,kind) for d,_,kind in date_mentions(left,pub) if kind in (1,2,3) and abs((d-pub).days)<=850}
                unique = {d for d,_ in explicit}
                anchor = next(iter(unique)) if len(unique)==1 and direction!="назад" else pub if direction=="назад" else None
                inferred = add_offset(anchor,sign*count,unit) if anchor else None
                yield count,unit,sign,anchor,inferred,stems(left),stems(right),stems(local),direction


def build(row, ids, sections, dates):
    query = row.question.lower().replace("ё","е")
    whole = stems(query)
    a,b = [stems(s) for s in events(query)]
    asked = date.fromisoformat(row.asked_at)
    target = unit_of(row.unit)
    related = a!=b and bool(a) and bool(b)
    ranked = defaultdict(dict)

    def share(w, text):
        return len(w&text)/max(1,len(w))

    def add(answer, doc, quality, interpretation):
        if answer is not None and quality>ranked[answer].get(doc,(-1.,""))[0]:
            ranked[answer][doc]=(quality,interpretation)

    for j,p in enumerate(ids):
        assert dates[p]<=asked
        for n,unit,sign,anchor,inferred,left,right,local,direction in sections[p]:
            coverage=share(whole,local)
            if coverage<.22:
                continue
            senior,junior = (left,right) if sign>0 else (right,left)
            left_hit = share(a,senior)
            right_hit = share(b,junior)
            exclusivity = left_hit+right_hit-share(a,junior)-share(b,senior)
            rank = (.53*coverage+.32*min(left_hit,right_hit)+.15*max(0.,exclusivity/2)+.18/(4+j))
            if row.answer_format=="date" and inferred and inferred<=asked:
                confidence = .48*share(whole, right)+.42*coverage+.10/(1+j)
                if direction=="назад":
                    confidence += .025
                add(str(inferred),p,confidence,"relative_date")
            if row.answer_format!="number" or not target or not related:
                continue
            # A duration must match both event descriptions before competing.
            if min(left_hit,right_hit)<.13 or exclusivity<.04:
                continue
            answer=convert(n,unit,target)
            if answer is None and anchor and inferred and max(anchor,inferred)<=asked:
                answer = str(elapsed(anchor,inferred,target))
                rank -= .03
            add(answer,p,rank,"relation_duration")

    proposals = []
    for value,docs in ranked.items():
        ordered = sorted(docs,key=lambda d:(-docs[d][0],d))
        p = docs[ordered[0]][0]+min(.07,.025*(len(ordered)-1))
        proposals.append((value,ordered[:4],p,docs[ordered[0]][1]))
    return sorted(proposals,key=lambda x:(-x[2],x[0]))[:10]


def paired(before,after,groups):
    sums = defaultdict(lambda:np.zeros(2))
    for a,b,g in zip(before,after,groups):
        sums[g] += [a["w"]*(b["s"]-a["s"]),a["w"]]
    totals=np.array(list(sums.values()))
    idx=np.random.default_rng(42).integers(0,len(totals),(2000,len(totals)))
    sample=totals[idx].sum(1)
    return np.quantile(100*sample[:,0]/sample[:,1],[.025,.975]).tolist()


def run():
    OUT.mkdir(exist_ok=True)
    train,test = [read(DATA/f"{part}.csv") for part in ("train","test")]
    qs = pd.concat([train,test]).drop(columns=["level","answer","evidence"])
    archive_path = CONTENT/"pool-followup-results"
    archive = pd.concat([read(archive_path/f"pool-followup{s}.csv") for s in ("-oof","")])
    ranks = json.loads((CONTENT/"independent-retrieval/ranks.json").read_text())
    assert set(ranks)==set(qs.index)==set(archive.index)
    focus = [r for r in qs.itertuples() if r.answer_format=="date" or (
             r.answer_format=="number" and unit_of(r.unit) and TEMPORAL.search(r.question.lower())
             and not TWO_REPORTS.search(r.question.lower()))]
    posts = pd.read_parquet(DATA/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    dates = {p:date.fromisoformat(str(d)) for p,d in posts.date.items()}
    groups = read(DATA/"train_groups.csv").group.loc[train.index]
    raw_ids = {r.Index:ranks[r.Index]["raw"][:36] for r in focus}
    wide_ids = {k:list(dict.fromkeys([*ids,*ranks[k]["expansion"][:36]])) for k,ids in raw_ids.items()}
    selected = sorted({p for ids in wide_ids.values() for p in ids})
    sections = {p:list(scan(posts.at[p,"text"],dates[p])) for p in selected}
    raw = {r.Index:build(r,raw_ids[r.Index],sections,dates) for r in focus}
    wide = {r.Index:build(r,wide_ids[r.Index],sections,dates) for r in focus}
    payload = json.dumps(wide,sort_keys=True).encode()
    (OUT/"candidates.json").write_bytes(payload)
    print("NTO_RELATIVE_PACKETS",len(focus),sum(bool(v) for v in wide.values()),flush=True)

    gold = {g["id"]:g for g in score.load_gold([str(DATA/"train.csv")])}
    folds = reader_folds(train,groups,ASSETS/"kaggle/four-output")
    folds.append((np.arange(len(train)),np.arange(len(train),len(qs))))
    current = {k:dict(answer=r.answer,evidence=list(map(int,r.evidence.split()))) for k,r in archive.iterrows()}

    def pick(k, options, threshold):
        if not options:
            return None
        value,docs,confidence,kind=options[0]
        floor,lead=threshold
        if confidence<floor or (len(options)>1 and confidence-options[1][2]<lead):
            return None
        return dict(answer=value,evidence=list(dict.fromkeys([*docs,*current[k]["evidence"]]))[:5])

    before = {k:score.score_item(item,current[k]) for k,item in gold.items()}
    policies = [(x,y) for x in (.18,.26,.34,.42,.50,.58,.66) for y in (.02,.06,.12)]
    merged = dict(current)
    choices=[]
    for fit,held in folds:
        ids = train.index[fit]
        gains=[]
        for a,b in GroupKFold(2).split(ids,groups=groups.loc[ids]):
            observed = Counter()
            for k in ids[b].intersection(list(raw)):
                for policy in policies:
                    pred=pick(k,raw[k],policy)
                    if pred:
                        old=before[k]
                        observed[policy]+=old["w"]*(score.score_item(gold[k],pred)["s"]-old["s"])
            gains.append(observed)
        allowed=[policy for policy in policies if min(a[policy] for a in gains)>0]
        policy=max(allowed,key=lambda p:sum(a[p] for a in gains)) if allowed else None
        choices.append(policy)
        if policy:
            for k in qs.index[held].intersection(list(wide)):
                pred=pick(k,wide[k],policy)
                if pred:
                    merged[k]=pred

    output={"choices":choices,"candidate_sha256":sha256(payload).hexdigest(),"strata":{}}
    for label, scope in {"all":list(gold),"date":[r.Index for r in focus if r.Index in gold and r.answer_format=="date"],
                        "duration":[r.Index for r in focus if r.Index in gold and r.answer_format=="number"]}.items():
        original=[before[k] for k in scope]
        final=[score.score_item(gold[k],merged[k]) for k in scope]
        oracle=[]
        for k in scope:
            options=[score.score_item(gold[k],dict(answer=v,evidence=list(dict.fromkeys([*docs,*current[k]["evidence"]]))[:5]))
                     for v,docs,*_ in wide.get(k,[])]
            oracle.append(max([before[k],*options],key=lambda v:v["s"]))
        output["strata"][label]={"n":len(scope),"proposed":sum(bool(wide.get(k)) for k in scope),
            "baseline":score.total(original),"merged":score.total(final),"oracle":score.total(oracle),
            "paired_ci":paired(original,final,groups.loc[scope])}
    for part,frame in (("train",train),("test",test)):
        result = pd.DataFrame([merged[qid] for qid in frame.index],index=frame.index)
        result.evidence = result.evidence.map(lambda ids:" ".join(map(str,ids)))
        target = OUT/f"relative-{part}.csv"
        result.to_csv(target)
        assert all(dates[int(doc)]<=date.fromisoformat(frame.at[k,"asked_at"]) for k,r in result.iterrows() for doc in r.evidence.split())
        assert not submission.validate_rows(submission.read_csv(target,["qid","answer","evidence"],exact=True),
                submission.read_csv(DATA/f"{part}.csv",["qid","answer_format"]),set(posts.index))
        if part=="test":
            assert result.index.equals(read(DATA/"sample_submission.csv").index)
        output[part]={"changes":int(result.ne(archive.loc[frame.index]).any(axis=1).sum()),"sha256":sha256(target.read_bytes()).hexdigest()}
    (OUT/"metrics.json").write_text(json.dumps(output,indent=2))
    print("NTO_RELATIVE_RESULT",json.dumps(output["strata"]),flush=True)


if __name__ == "__main__":
    run()

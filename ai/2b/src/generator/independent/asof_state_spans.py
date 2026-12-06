"""Verify an ongoing state from dated source statements on both sides of a period."""

from collections import defaultdict
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from yesno_calendar_claims import explicit, intervals, question_window, terms


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/asof-state-spans")
SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
PLAN_QUERY = re.compile(r"\b(?:есть|был[оиа]?|существу\w*|сохранил\w*)\s+ли\s+"
                        r"(?:(?:сейчас|еще|официальн\w*|у\s+властей)\s+){0,3}(?:план\w*|намерен\w*)")
SERVICE_QUERY = re.compile(r"маршрут\w*|трамва\w*|вагон\w*|жетон\w*|проезд\w*")
SERVICE_STATE = re.compile(r"ходил\w*|ходят|курсир\w*|действовал\w*|можно\s+ли|принимал\w*|работал\w*")
WORK_QUERY = re.compile(r"\b(?:шли|шло|велись|ведутся|продолжал\w*|продолжа\w*)\s+ли\b|\bли\b.{0,50}строительств")
HISTORICAL = re.compile(r"\b(?:впервые|первый\s+раз|когда\s+начал|начал\w*\s+ли)\b")
PLAN_OUTCOME = re.compile(r"\b(?:планируется|намечено|возобновлено\s+обсуждение|предлагают\s+построить)\b")
DROP_PLAN = re.compile(r"\b(?:не\s+планиру\w*|отказал\w*\s+от\s+план\w*|отменил\w*\s+план\w*)\b")
DISRUPTION = re.compile(r"\b(?:останов\w*|приостанов\w*|прекратил\w*|отмен\w*|закрыл\w*|"
                        r"перерыв|не\s+ход\w*)\b")
START = {
    "service": re.compile(r"\b(?:возобновил\w*|возобновляется|вышли\s+на\s+маршрут\w*|"
                          r"запустили\s+движение|начали\s+ходить)\b"),
    "work": re.compile(r"\b(?:начал\w*\s+(?:работ\w*|строительств\w*)|стартовали\s+работы|"
                       r"строительств\w*(?:\s+[\w«»\-]+){0,8}\s+начал\w*)\b"),
}
ACTIVE = {
    "service": re.compile(r"\b(?:ходят|курсир\w*|ходил\w*|действуют|принимают|движение\s+возобновлен\w*)\b"),
    "work": re.compile(r"\b(?:ведутся\s+работы|работы\s+ведутся|идут\s+работы|работы\s+идут|"
                        r"идет\s+полным\s+ходом|продолжается\s+строительство|"
                        r"строительство\s+продолжается)\b"),
}
SCHEDULE = re.compile(r"\b(?:выйдут|пойдут|появятся|будут\s+ходить|увеличится|возобновится)\b")
UNCERTAIN = re.compile(r"\b(?:может|могут|предлагают|если|возможно|планиру\w*|ожида\w*)\b")
STATE_STOP = set("есть были сохра план намер шли шло вел ведут можно ходил ходят дейст "
                 "работ строи начал продо срок перв серед конце перед".split())


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def subject(text):
    raw = terms(text)
    if "вагон" in raw and raw.intersection(("кольц","маршр","трамв")):
        raw.remove("вагон")
        raw.add("трамв")
    return {w for w in raw if not any(w.startswith(stop) for stop in STATE_STOP)}


def mode(question):
    if PLAN_QUERY.search(question):
        return "plan"
    if HISTORICAL.search(question):
        return None
    if SERVICE_QUERY.search(question) and SERVICE_STATE.search(question):
        return "service"
    if WORK_QUERY.search(question):
        return "work"
    return None


def local_date(sentence, position, published, latest):
    choices = [value for value in intervals(sentence, published.year, precise=True)
               if value.precision >= 2 and abs(value.position - position) <= 68 and value.start <= latest]
    return min(choices, key=lambda x: abs(x.position - position), default=None)


def proposals(question, asked, state, limits, docs, posts):
    anchors = subject(question)
    records = defaultdict(list)

    def remember(tag, first, last, pid, quality, words):
        records[tag].append((first, last, int(pid), float(quality), words & anchors))

    for rank, pid in enumerate(docs):
        published, raw = posts[pid]
        assert published <= asked
        sentences = [s for s in SENTENCES.split(raw.lower().replace("ё", "е")) if s.strip()]
        for i, sentence in enumerate(sentences):
            context = " ".join(sentences[max(i - 1, 0):i + 2])
            local = subject(sentence)
            words = subject(context)
            relevance = max(len(local & anchors), .75 * len(words & anchors)) / max(1, len(anchors))
            if relevance < .23 or len(words & anchors) < 2:
                continue
            quality = .74 * relevance + .13 / (1 + rank) + .13
            if state == "plan":
                age = (asked - published).days
                if age <= 100 and DROP_PLAN.search(sentence):
                    remember("stop", published, published, pid, quality, words)
                elif age <= 100 and list(explicit(PLAN_OUTCOME,sentence)):
                    remember("plan", published, published, pid, quality, words)
                continue
            if DISRUPTION.search(sentence):
                remember("stop", published, published, pid, quality, words)
            for kind, pattern in (("start", START[state]), ("active", ACTIVE[state])):
                for hit in explicit(pattern, sentence):
                    if UNCERTAIN.search(sentence[max(0,hit.start()-36):hit.start()]):
                        continue
                    date_hint = local_date(sentence, hit.start(), published, asked)
                    if date_hint and date_hint.start > published:
                        continue
                    first, last = (date_hint.start, min(date_hint.end,published)) if date_hint else (published,published)
                    remember(kind, first, last, pid, quality, words)
            if state == "service":
                for hit in explicit(SCHEDULE, sentence):
                    date_hint = local_date(sentence, hit.start(), published, asked)
                    if date_hint:
                        remember("schedule", date_hint.start, date_hint.end, pid, quality, words)

    offers = {"point": [], "interval": []}
    if state == "plan":
        stopped = max((x[0] for x in records["stop"]), default=date.min)
        offers["point"] = [(quality, (pid,)) for first,_,pid,quality,_ in records["plan"] if first > stopped]
    else:
        lo, hi = limits
        offers["point"] = [(quality, (pid,)) for first,last,pid,quality,_ in records["active"]
                           if lo <= first <= last <= hi]
        for first,last,p,quality,topic in [*records["start"], *records["active"]]:
            if last >= lo:
                continue
            if any(last <= s[0] <= hi and len(s[4] & topic) >= 1 and s[3] >= quality - .11
                   for s in records["stop"]):
                continue
            for after,end,q,support,other in records["active"]:
                if p != q and hi <= after <= asked and len(topic & other) >= 2:
                    offers["interval"].append((.52 * quality + .48 * support, (q,p)))
            if state == "service" and (lo-last).days <= 42:
                for after,end,q,support,other in records["schedule"]:
                    if p != q and after <= hi and lo <= end and len(topic & other) >= 2:
                        offers["interval"].append((.50 * quality + .46 * support, (p,q)))
    return {arm: max(values, default=None, key=lambda r:r[0]) for arm,values in offers.items()}


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    sys.path[:0]=[str(data),str(next(INPUT.rglob("split_by_ids.py")).parent)]
    import score,submission
    from split_by_ids import reader_folds

    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    groups=read(data/"train_groups.csv").group.loc[train.index]
    q=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    origin=pd.concat([read(story/f"pool-followup{suffix}.csv") for suffix in ("-oof","")])
    article=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"])
    posts={int(p):(date.fromisoformat(str(d)[:10]),text) for p,d,text in article.itertuples(index=False,name=None)}
    rank_file=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="local-window-retrieval")
    raw=rank_file.read_bytes()
    ranks_sha=sha256(raw).hexdigest()
    assert ranks_sha==json.loads(rank_file.with_name("metrics.json").read_bytes())["ranks_sha256"]
    ranks=json.loads(raw)
    packets={}
    for row in q.itertuples():
        if row.answer_format!="yesno":
            continue
        k=row.Index
        question=row.question.lower().replace("ё","е")
        kind=mode(question)
        if not kind:
            continue
        asked=date.fromisoformat(row.asked_at)
        parsed=question_window(question,asked,precise=True)
        if kind!="plan" and not parsed:
            continue
        limits=parsed[0] if parsed else None
        if limits:
            if limits[0]>asked:
                continue
            limits=(limits[0],min(limits[1],asked))
        ids=list(dict.fromkeys([*map(int,origin.at[k,"evidence"].split()),*ranks[k]["background"]]))[:48]
        packets[k]=proposals(question,asked,kind,limits,ids,posts)
    frozen=json.dumps(packets,sort_keys=True).encode()
    (OUT/"candidates.json").write_bytes(frozen)
    gold={g["id"]:g for g in score.load_gold([str(data/"train.csv")])}

    def compute(frame):
        return {k:score.score_item(g,dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split()))
                for k,g in gold.items()}

    original=compute(origin)
    def propose(k,method,threshold=0.):
        result=packets[k][method]
        if not result or result[0]<threshold or origin.at[k,"answer"]=="yes":
            return None
        refs=list(dict.fromkeys([*result[1],*map(int,origin.at[k,"evidence"].split())]))[:5]
        return dict(answer="yes",evidence=refs)

    modes=("point","interval")
    frames={name:origin.copy() for name in (*modes,"guarded")}
    gates=[(name,threshold) for name in modes for threshold in (.38,.48,.57,.67)]
    folds=reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
    selected=[]
    for fit,held in folds:
        keys=train.index[fit].intersection(packets)
        gains=defaultdict(list)
        if groups.loc[keys].nunique()>=3:
            for _,valid in GroupKFold(3).split(keys,groups=groups.loc[keys]):
                for gate in gates:
                    changes=[(k,propose(k,*gate)) for k in keys[valid]]
                    gains[gate].append(sum(gold[k]["_w"]*(score.score_item(gold[k],guess)["s"]-original[k]["s"])
                                           for k,guess in changes if guess))
        accepted=[gate for gate,values in gains.items() if min(values)>=0 and sum(v>0 for v in values)>=2]
        choice=max(accepted,key=lambda gate:sum(gains[gate])) if accepted else None
        selected.append(choice)
        for k in q.index[held].intersection(packets):
            for name,frame in frames.items():
                alternative=(propose(k,*choice) if choice else None) if name=="guarded" else propose(k,name)
                if alternative:
                    frame.loc[k]="yes"," ".join(map(str,alternative["evidence"]))
    scope=train.index.intersection(packets)
    report=dict(baseline=score.total(original.values()), scope=len(scope), gates=selected,
                ranks_sha256=ranks_sha, candidates_sha256=sha256(frozen).hexdigest(), arms={})
    for name,frame in frames.items():
        metrics=dict(S=score.total(compute(frame).values()),files={})
        for part,subset in (("train",train),("test",test)):
            path=OUT/f"{name}-{part}.csv"
            out=frame.loc[subset.index]
            out.to_csv(path)
            assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts))
            assert all(posts[int(p)][0].isoformat()<=subset.at[k,"asked_at"] for k,refs in out.evidence.items() for p in refs.split())
            if part=="test":
                assert out.index.equals(read(data/"sample_submission.csv").index)
            metrics["files"][part]=dict(changes=int(out.ne(origin.loc[out.index]).any(axis=1).sum()),
                                        sha256=sha256(path.read_bytes()).hexdigest())
        report["arms"][name]=metrics
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_ASOF_STATE_RESULT",report["scope"],{k:v["S"] for k,v in report["arms"].items()},flush=True)


if __name__=="__main__":
    run()

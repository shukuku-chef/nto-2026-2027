"""Verify yes/no claims about an event or report in an explicit time interval."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from word_date_mentions import BOUNDARY_DATE, WORD_DATE, written_dates


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/yesno-calendar-claims")
MONTHS = "январ феврал март апрел ма июн июл август сентябр октябр ноябр декабр".split()
MONTHS_RX = r"январ\w*|феврал\w*|март\w*|апрел\w*|ма[йяе]|июн\w*|июл\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*"
NAMED = re.compile(rf"\b(?:(?P<day>\d{{1,2}})\s+)?(?P<month>{MONTHS_RX})"
                   r"(?:\s*[,]?\s*(?P<year>20\d\d)(?:-м|\s*г(?:\.|ода|оду)?)?)?\b")
NUMERIC = re.compile(r"\b(?:(?P<y1>20\d\d)-(?P<m1>\d{2})-(?P<d1>\d{2})|"
                     r"(?P<d2>\d{1,2})[./](?P<m2>\d{1,2})[./](?P<y2>20\d\d))\b")
YEAR = re.compile(r"\b20\d\d(?=\s+г(?:од|\.)|-м\b)")
TOKEN = re.compile(r"[а-яa-z0-9]{3,}")
SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
CLAUSES = re.compile(r";|,\s*(?:но|а\s+затем|однако|а\s+вместо)\s+")
REPORT = re.compile(r"\b(?:сообщал\w*|сообщил\w*|опубликов\w*|публикаци\w*|объявил\w*|рассказал\w*|упоминал\w*)\b")
REPORT_ASK = re.compile(r"\b(?:(?:сообщ\w*|объяв\w*|опубликов\w*|упомин\w*)\s+ли|"
                        r"ли\s+(?:публично\s+)?(?:сообщ\w*|объяв\w*|опубликов\w*|упомин\w*))\b")
ACTUAL = re.compile(r"\b(?:прошел|прошла|прошло|состоял\w*|открыл\w*|запустил\w*|заработал\w*|заверш\w*|начал\w*|"
                    r"появил\w*|подписал\w*|построил\w*|ввел\w*|провел\w*|произош\w*|вступил\w*|"
                    r"открыт\w*|построен\w*|запущен\w*)\b")
ONGOING = re.compile(r"\b(?:действовал\w*|работал\w*|действует|работает|продолжал\w*|оставал\w*)\b")
ONGOING_EXT = re.compile(r"\b(?:ведутся|продолжа\w*|идут\s+работ\w*|работы\s+идут|"
                         r"ходят|ходили|курсир\w*|действуют|действовали|принимают|принимали|"
                         r"оплатить\s+можно|можно\s+оплатить)\b")
PLANS = re.compile(r"\b(?:планиру\w*|запланир\w*|обещал\w*|намеч\w*|ожида\w*|предстоит|состоится|откроет\w*|пройдет|начнет\w*)\b")
CANCEL = re.compile(r"\b(?:отменил\w*|отменен\w*|не\s+состоял\w*|не\s+состоится|не\s+открыл\w*|не\s+будет\s+проводиться)\b")
NEGATIVE = re.compile(r"\b(?:не|вряд\s+ли)\s+(?:\w+\s+){0,2}$")
UNCERTAIN = re.compile(r"\b(?:если|может|возможно|ожидал\w*|долж\w*|планир\w*)\b")
BOUNDARY = re.compile(r"\b(до|к|после|начиная\s+с|с)\s*$")
MONTH_PART = re.compile(r"\b(?:в\s+)?(начале|середине|конце)\s*$")
STOP = set("что как это этот эта эти его ее они для была было были или при где когда сколько какой какая какие уже между если имеет есть над еще нет так тех тот том кто оба году года время после перед ответ верно архив архиве публикация публикации новость новости сообщении известно состояние статус январе феврале марте апреле мае июне июле августе сентябре октябре ноябре декабре".split())


@dataclass(frozen=True)
class Window:
    start: date
    end: date
    position: int
    stop: int
    precision: int


def read(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid",verify_integrity=True)


def terms(text):
    return {w[:5] for w in TOKEN.findall(text) if w not in STOP and not w.isdigit()}


def unique(values):
    return list(dict.fromkeys(values))


def month_window(year,month):
    first=date(year,month,1)
    last=date(year+(month==12),month%12+1,1)-timedelta(days=1)
    return first,last


def intervals(text,default_year=None,precise=False):
    found=[]
    taken=[]
    for m in NUMERIC.finditer(text):
        y=int(m["y1"] or m["y2"])
        month=int(m["m1"] or m["m2"])
        day=int(m["d1"] or m["d2"])
        try:
            exact=date(y,month,day)
        except ValueError:
            continue
        found.append(Window(exact,exact,m.start(),m.end(),3))
        taken.append((m.start(),m.end()))
    if precise:
        for pattern in (WORD_DATE,BOUNDARY_DATE):
            for m in pattern.finditer(text):
                if not m["year"] and default_year is None:
                    continue
                year=int(m["year"]) if m["year"] else default_year
                exact=next((value for value,_,_ in written_dates(m[0],date(year,1,1)) if value.year==year),None)
                if exact:
                    found.append(Window(exact,exact,m.start(),m.end(),3))
                    taken.append((m.start(),m.end()))
    for m in NAMED.finditer(text):
        if precise and any(a<m.end() and m.start()<b for a,b in taken):
            continue
        if not m["year"] and default_year is None:
            continue
        year=int(m["year"]) if m["year"] else default_year
        month=next(i for i,stem in enumerate(MONTHS,1) if m["month"].startswith(stem))
        if m["day"]:
            try:
                first=last=date(year,month,int(m["day"]))
            except ValueError:
                continue
        else:
            first,last=month_window(year,month)
        found.append(Window(first,last,m.start(),m.end(),3 if m["day"] else 2))
        taken.append((m.start(),m.end()))
    for m in YEAR.finditer(text):
        if any(a<=m.start()<b for a,b in taken):
            continue
        y=int(m[0])
        found.append(Window(date(y,1,1),date(y,12,31),m.start(),m.end(),1))
    return sorted(found,key=lambda d:d.position)


def question_window(text,asked,precise=False):
    mentions=intervals(text,precise=precise)
    if len(mentions)!=1:
        return None
    value=mentions[0]
    preceding=text[max(0,value.position-24):value.position]
    boundary=BOUNDARY.search(preceding)
    start,end=value.start,value.end
    part=MONTH_PART.search(preceding) if precise and value.precision==2 else None
    if part:
        first,last={"начале":(1,10),"середине":(11,20),"конце":(21,end.day)}[part[1]]
        start,end=start.replace(day=first),end.replace(day=last)
    if boundary:
        key=boundary[1]
        if key in ("до","к"):
            start=date(2000,1,1)
            end=value.start-timedelta(days=key=="до")
        else:
            start=value.end+timedelta(days=key=="после")
            end=asked
    if start>end:
        return None
    return (start,end),value.precision


def relation(event,limit):
    """Return +1 for containment, -1 for separation, and 0 for partial overlap."""
    a,b=event
    c,d=limit
    if b<c or a>d:
        return -1
    return 1 if c<=a and b<=d else 0


def explicit(pattern,clause):
    for found in pattern.finditer(clause):
        left=clause[max(0,found.start()-45):found.start()]
        if NEGATIVE.search(left) or UNCERTAIN.search(left) and pattern in (ACTUAL,ONGOING,ONGOING_EXT):
            continue
        yield found


def clause_outcomes(clause,publication,asked,limit,mode,apply_window,precise=False,extend_state=False):
    dates=intervals(clause,publication.year,precise=precise)
    if mode=="report":
        if not (REPORT.search(clause) or ACTUAL.search(clause) or PLANS.search(clause)):
            return
        state=relation((publication,publication),limit) if apply_window else 1
        if state>0:
            yield "yes",.65
        return
    cancellation=list(explicit(CANCEL,clause))
    state_patterns=(ONGOING,ONGOING_EXT) if extend_state else (ONGOING,)
    states=[m for pattern in state_patterns for m in explicit(pattern,clause)]
    action=[*explicit(ACTUAL,clause),*states]
    plan=list(explicit(PLANS,clause))
    long_lived=bool(ONGOING.search(clause) or extend_state and ONGOING_EXT.search(clause))
    for label,mentions in (("no",cancellation),("yes",action),("promised",plan)):
        for token in mentions:
            near=[v for v in dates if abs(v.position-token.start())<=75]
            if near:
                near.sort(key=lambda d:abs(d.position-token.start())+(3-d.precision)*7)
                chosen=near[0]
                if label=="yes" and chosen.start>asked:
                    continue
                where=(chosen.start,chosen.end)
                weight=.68+.09*chosen.precision
            else:
                where=(publication,publication)
                weight=.59
            state=relation(where,limit) if apply_window else 1
            if state>0:
                yield label,weight
            elif state<0 and label=="yes" and near and mode=="single" and not long_lived:
                yield "no",weight-.16
            elif state<0 and label=="promised" and where[0]>limit[1]:
                yield "promised",weight-.10


def collect(row,ids,posts,times,limit,mode,timed,precise=False,extend_state=False):
    wanted=terms(row.question.lower().replace("ё","е"))
    asked=date.fromisoformat(row.asked_at)
    output=defaultdict(dict)
    for rank,p in enumerate(ids):
        stamp=times[p]
        assert stamp<=asked
        article=posts.at[p,"text"].lower().replace("ё","е")
        sentences=[s for s in SENTENCES.split(article) if s.strip()]
        for i,line in enumerate(sentences):
            before=sentences[i-1][-155:] if i else ""
            for clause in CLAUSES.split(line):
                direct=len(wanted&terms(clause))/max(1,len(wanted))
                joined=len(wanted&terms(before+" "+clause))/max(1,len(wanted))
                overlap=max(direct,.68*joined)
                if overlap<(.30 if mode=="report" else .22):
                    continue
                for label,bonus in clause_outcomes(clause,stamp,asked,limit,mode,timed,precise,extend_state):
                    strength=.66*overlap+.23*bonus+.12/(1+rank)
                    output[label][p]=max(output[label].get(p,0.),strength)
    rows=[]
    for label,values in output.items():
        ids=sorted(values,key=lambda p:(-values[p],p))
        strength=values[ids[0]]+.025*min(len(ids)-1,3)
        rows.append((label,float(strength),list(map(int,ids[:3]))))
    return sorted(rows,key=lambda a:-a[1])


def pick(k,packets,base,method,margin=0.,floor=0.):
    candidates=packets[k][method]
    if not candidates:
        return None
    label,strength,refs=candidates[0]
    runner=candidates[1][1] if len(candidates)>1 else 0.
    if strength<floor or strength-runner<margin:
        return None
    return dict(answer=label,evidence=unique([*refs,*base[k]["evidence"]])[:5])


def run(precise_states=False):
    output=OUT.with_name("yesno-calendar-state-refinement") if precise_states else OUT
    output.mkdir(exist_ok=True,parents=True)
    root=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    newer=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    assert sha256(newer.read_bytes()).hexdigest()==json.loads(newer.with_name("metrics.json").read_bytes())["sha256"]
    ranks=json.loads(newer.read_bytes())
    old_ranks=json.loads((story/"independent-story-ranks.json").read_bytes())
    archive=next(INPUT.rglob("portable-evaluation.json")).parent/"reference/2b/e5-vectors.npy"
    sys.path[:0]=[str(root),str(next(INPUT.rglob("split_by_ids.py")).parent)]
    import score,submission
    from split_by_ids import reader_folds

    train,test=[read(root/f"{part}.csv") for part in ("train","test")]
    q=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    origin=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    groups=read(root/"train_groups.csv").group.loc[train.index]
    base={k:dict(answer=r.answer,evidence=list(map(int,r.evidence.split()))) for k,r in origin.iterrows()}
    posts=pd.read_parquet(root/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    times={p:date.fromisoformat(str(d)[:10]) for p,d in posts.date.items()}
    days=pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
    dense=np.load(archive,mmap_mode="r")
    assert len(dense)==len(posts)+len(q) and posts.index.is_unique
    doc_ids=posts.index.to_numpy()
    gold={g["id"]:g for g in score.load_gold([str(root/"train.csv")])}
    old={k:score.score_item(g,base[k]) for k,g in gold.items()}

    def target_docs(index,limit,mode,asked,raw):
        a,b=limit
        lo=np.datetime64(a-timedelta(days=0 if mode=="report" else 10))
        hi=np.datetime64(min(b+timedelta(days=0 if mode=="report" else 22),asked))
        possible=np.flatnonzero((days>=lo)&(days<=hi))
        related=dense[len(q)+possible]@dense[index]
        n=min(26,len(possible))
        recent=[]
        if n:
            order=np.argpartition(-related,n-1)[:n]
            order=order[np.lexsort((order,-related[order]))]
            recent=list(map(int,doc_ids[possible[order]]))
        return unique([*raw[:7],*recent,*raw[7:]])[:19]

    packets={}
    precision_changes=[]
    for index,row in enumerate(q.itertuples()):
        if row.answer_format!="yesno":
            continue
        text=row.question.lower().replace("ё","е")
        if re.search(r"\bне\s+(?:был|состоял|прош|откр|работ|объяв)",text):
            continue
        asked=date.fromisoformat(row.asked_at)
        parsed=question_window(text,asked)
        precise=question_window(text,asked,precise=True) if precise_states else None
        if not parsed and not precise:
            continue
        mode="report" if REPORT_ASK.search(text) else "single" if ACTUAL.search(text) else "state"
        k=row.Index
        mixed=[p for pair in zip(old_ranks[k]["raw"],ranks[k]["dense"]) for p in pair]
        raw=unique([*base[k]["evidence"],*mixed])[:19]
        packets[k]=dict.fromkeys(("static","window","targeted"),[])
        if parsed:
            limit,_=parsed
            enhanced=target_docs(index,limit,mode,asked,raw)
            packets[k].update(static=collect(row,raw,posts,times,limit,mode,False),
                              window=collect(row,raw,posts,times,limit,mode,True),
                              targeted=collect(row,enhanced,posts,times,limit,mode,True))
        if precise_states:
            labels=("exact_window","exact_targeted","ongoing_targeted")
            packets[k].update(dict.fromkeys(labels,[]))
            if precise:
                adjusted,_=precise
                refined=target_docs(index,adjusted,mode,asked,raw)
                packets[k].update(
                    exact_window=collect(row,raw,posts,times,adjusted,mode,True,precise=True),
                    exact_targeted=collect(row,refined,posts,times,adjusted,mode,True,precise=True),
                    ongoing_targeted=collect(row,refined,posts,times,adjusted,mode,True,precise=True,extend_state=True))
                if parsed!=precise:
                    precision_changes.append(k)
    print("NTO_TEMPORAL_CLAIMS_READY",len(packets),flush=True)

    modes=("static","window","targeted")
    if precise_states:
        modes=(*modes,"exact_window","exact_targeted","ongoing_targeted")
    arms={mode:origin.copy() for mode in (*modes,"guarded")}
    gates=[(method,margin,floor) for method in modes[1:]
           for margin in (.035,.075,.13) for floor in (.47,.58,.67,.75)]
    folds=reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
    selected=[]
    for fit,held in folds:
        keys=train.index[fit].intersection(packets)
        nested=[]
        for _,valid in GroupKFold(3).split(keys,groups=groups.loc[keys]):
            gains=Counter()
            for k in keys[valid]:
                for gate in gates:
                    value=pick(k,packets,base,*gate)
                    if value:
                        gains[gate]+=gold[k]["_w"]*(score.score_item(gold[k],value)["s"]-old[k]["s"])
            nested.append(gains)
        allowed=[g for g in gates if min(x[g] for x in nested)>=0 and sum(x[g]>0 for x in nested)>=2]
        chosen=max(allowed,key=lambda x:sum(y[x] for y in nested)) if allowed else None
        selected.append(chosen)
        for k in q.index[held].intersection(packets):
            for method,frame in arms.items():
                value=(pick(k,packets,base,*chosen) if chosen else None) if method=="guarded" else pick(k,packets,base,method)
                if value:
                    frame.loc[k]=value["answer"]," ".join(map(str,value["evidence"]))

    scope=train.index.intersection(packets)
    report={"baseline":score.total(old.values()),"groups":int(groups.loc[scope].nunique()),"questions":len(scope),
            "scope_base":score.total([old[k] for k in scope]),"chosen":selected,"coverage":{},"arms":{}}
    if precise_states:
        report["precision_changes"]={part:sum(k in subset.index for k in precision_changes)
                                     for part,subset in (("train",train),("test",test))}
    wrong=[k for k in scope if old[k]["a"]<0]
    for mode in modes:
        report["coverage"][mode]={"known_wrong":len(wrong),
             "correct_candidate":sum(any(a==gold[k]["answer"] for a,_,_ in packets[k][mode]) for k in wrong),
             "grounded_candidate":sum(any(a==gold[k]["answer"] and set(refs)&set(gold[k]["_G"]) for a,_,refs in packets[k][mode]) for k in wrong)}
    for mode,frame in arms.items():
        files={}
        for part,subset in (("train",train),("test",test)):
            path=output/f"{mode}-{part}.csv"
            out=frame.loc[subset.index]
            out.to_csv(path)
            assert all(str(times[int(p)])<=subset.at[k,"asked_at"] for k,r in out.iterrows() for p in r.evidence.split())
            assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                submission.read_csv(root/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            if part=="test":
                assert out.index.equals(read(root/"sample_submission.csv").index)
            files[part]=dict(changes=int(out.ne(origin.loc[subset.index]).any(axis=1).sum()),sha256=sha256(path.read_bytes()).hexdigest())
        after={k:score.score_item(g,dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split()))
               for k,g in gold.items()}
        blocks=defaultdict(lambda:np.zeros(2))
        for k,r in old.items():
            blocks[groups[k]]+=r["w"]*np.array([after[k]["s"]-r["s"],1.])
        b=np.array(list(blocks.values()))
        resample=b[np.random.default_rng(42).integers(len(b),size=(1200,len(b)))].sum(1)
        report["arms"][mode]=dict(S=score.total(after.values()),scope=score.total([after[k] for k in scope]),
             CI=np.quantile(100*resample[:,0]/resample[:,1],[.025,.975]).tolist(),files=files)
    raw=json.dumps(packets,sort_keys=True).encode()
    (output/"candidates.json").write_bytes(raw)
    report["candidates_sha256"]=sha256(raw).hexdigest()
    (output/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_TEMPORAL_CLAIMS_RESULT",report["coverage"],{k:m["S"] for k,m in report["arms"].items()},flush=True)


if __name__=="__main__":
    with threadpool_limits(3):
        run()

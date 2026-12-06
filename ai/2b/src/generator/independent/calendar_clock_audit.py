"""Compare how calendar endpoints are grounded and ordered."""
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


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/calendar-clock-audit")
UNITS = {word: unit for unit, forms in {
    "days": "день дня дней дни суток сутки days",
    "weeks": "неделя недели недель weeks",
    "months": "месяц месяца месяцев месяцы months",
    "years": "год года лет годы years",
}.items() for word in forms.split()}
ELAPSED = re.compile(r"прош[елё]|между|отделя|разниц|период|срок|спустя|длил|занял|с момента|со дня|раньше|позже|через|от .* до ")
REPORT = re.compile(r"сообщ|рассказ|опубликов|публик|писал|написал|объяв")
OBSERVE = re.compile(r"даты вопроса|дату вопроса|на момент вопроса|к моменту вопроса|по состоянию|до сегодня|к этому дню")
SYMMETRIC = re.compile(r"между|отделя|разниц|интервал|раньше|позже")
ENDPOINT = re.compile(r"\b(?:перв\w*|последн\w*|состоял\w*|перенес\w*|планир\w*|объяв\w*)\b")
TOKEN = re.compile(r"[а-яa-z0-9]{3,}")
SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
WEEK_CUE = re.compile(r"(?:\b(?:в|во|к|до|после|прошлую|минувш\w+|этот|эту)\s+|\bна\s+)")
ISO_DATE = re.compile(r"\b20\d\d-\d\d-\d\d\b")
STOP = set("что как это этот эта эти его ее они для была было были или при где когда сколько какой какая какие уже между если имеет есть над еще нет так тех тот том кто оба году года день дни дней месяц месяцев лет время после перед прошло полных момент сообщении сообщение публикации новость".split())
MONTH_ADJECTIVES = (
    "январск","февральск","мартовск","апрельск","майск","июньск",
    "июльск","августовск","сентябрьск","октябрьск","ноябрьск","декабрьск",
)
ANNIVERSARY = re.compile(r"\b(\d{2,3})[\s\-‐–—]*(?:лети|летн|лет\b)")
EVENT_YEAR = re.compile(r"\bв\s+(20\d\d)\s+году\b")
DECLARED_DATES = re.compile(r"\bпо\s+(?:объявленн|заявленн|опубликованн)\w*\s+дат\w*")
FIRST_EVENT = re.compile(r"\bперв\w*\b")
REPORT_NOUN = re.compile(r"\b(?:новост|сообщен|публикаци|стать|заметк)\w*\b")
SEASONS = {"летн":(6,7,8),"осенн":(9,10,11),"зимн":(12,1,2),"весенн":(3,4,5)}
COUNT_ANCHOR = re.compile(r"\b\d{2,4}\b")


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def unit_of(raw):
    return UNITS.get(raw.lower().replace("полных ", "").strip())


def words(text):
    return {w[:5] for w in TOKEN.findall(text) if w not in STOP}


def overlap(a, b):
    return len(a & b) / max(len(a), 1)


def elapsed(first,last,unit):
    days=(last-first).days
    if unit in ("days","weeks"):
        return days if unit=="days" else days//7
    months=(last.year-first.year)*12+last.month-first.month-(last.day<first.day)
    return months if unit=="months" else months//12


def mentions(text, published, parser):
    yield from parser(text, published)
    for token in ISO_DATE.finditer(text):
        try:
            yield date.fromisoformat(token[0]), token.start(), 6
        except ValueError:
            continue


def sentence_spans(text):
    begin = 0
    for gap in SENTENCES.finditer(text):
        yield begin, gap.start(), words(text[begin:gap.start()])
        begin = gap.end()
    yield begin, len(text), words(text[begin:])


def role_constraint(text):
    month=[i for i,stem in enumerate(MONTH_ADJECTIVES,1) if re.search(rf"\b{stem}\w*",text)]
    age=set(ANNIVERSARY.findall(text))
    return (month[0] if len(month)==1 else None,next(iter(age)) if len(age)==1 else None)


def report_role(text):
    head=" ".join(text.split()[:5])
    match=REPORT_NOUN.search(head)
    if not match:
        return None
    months=next((months for stem,months in SEASONS.items() if stem in head[:match.start()]),())
    counts={n for n in COUNT_ANCHOR.findall(text) if not 1900<=int(n)<=2100}
    return months,counts


def evidence_roles(row, ids, posts, times, unit, helpers, constrain=False, announced_year=None, publication_only=False):
    parser, split = helpers
    asked = date.fromisoformat(row.asked_at)
    question = row.question.lower().replace("ё", "е")
    left, right = split(question)
    whole = words(question)
    roles = [words(left), words(right)]
    role_flags = [(bool(REPORT.search(s)), bool(ENDPOINT.search(s))) for s in (left, right)]
    core, full = [[], []], [[], []]
    constraints=[role_constraint(s) for s in (left,right)] if constrain and left!=right else [(None,None)]*2
    publications=[report_role(s) for s in (left,right)] if publication_only else None

    def add(day, pid, quality, views, is_extra):
        for side in range(2):
            if quality[side] is None:
                continue
            entry = (float(quality[side]), day, int(pid), views[side])
            if not is_extra:
                core[side].append(entry)
            full[side].append(entry)

    for depth, pid in enumerate(ids):
        published = times[pid]
        assert published <= asked
        text = posts.at[pid, "text"].lower().replace("ё", "е")
        statements = list(sentence_spans(text))
        best_contexts = [max(statements, key=lambda x: overlap(role, x[2])) for role in roles]
        for day, point, kind in mentions(text, published, parser):
            if day > asked or abs((day - published).days) > 1600:
                continue
            if publication_only and kind!=0:
                continue
            if announced_year and (day.year!=announced_year or kind not in (1,2,3,6)):
                continue
            weekday = kind in (4, 5)
            if weekday and not WEEK_CUE.search(text[max(0, point-31):point]):
                continue
            local = text[max(0,point-82):point+109]
            nearby = words(local)
            contexts=[text[a:b] for a,b,_ in best_contexts] if kind==0 else [local,local]
            views = [ctx[2] for ctx in best_contexts] if kind == 0 else [nearby, nearby]
            quality = []
            for side,(reports,event) in enumerate(role_flags):
                month,age=constraints[side]
                if month is not None and day.month!=month or age is not None and age not in ANNIVERSARY.findall(contexts[side]):
                    quality.append(None)
                    continue
                if publications:
                    season,counts=publications[side]
                    if season and day.month not in season or not counts.issubset(COUNT_ANCHOR.findall(text)):
                        quality.append(None)
                        continue
                view = views[side]
                value = .60*overlap(roles[side],view)+.23*overlap(whole,view)+.13/(1+depth)
                value += .18*(reports and kind==0)+.075*(event and kind in (1,2,6))
                value -= .04*(weekday or kind==3)
                if announced_year and FIRST_EVENT.search((left,right)[side]):
                    before=text[max(0,point-62):point]
                    sentence=re.split(r"[.!?;\n]",before)[-1]
                    value+=.22*bool(FIRST_EVENT.search(sentence))
                quality.append(value)
            add(day, pid, quality, views, weekday or kind==6)

    def reduce(items):
        seen = {}
        for value in sorted(items,key=lambda x: -x[0]):
            seen.setdefault(value[1:3],value)
        return list(seen.values())[:20]

    core = [reduce(side) for side in core]
    full = [reduce(side) for side in full]
    fixed = [[], []]
    for side, clause in enumerate((left,right)):
        if publication_only:
            break
        explicit=False
        for day,position,kind in mentions(clause,asked,parser):
            if kind in (1,2,3,6) and day<=asked:
                if left==right:
                    prior=clause[max(0,position-22):position]
                    actual=1 if re.search(r"\b(?:до|по|перед|к)\s+$",prior) else 0
                    if side!=actual:
                        continue
                fixed[side].append((.88,day,0,roles[side]))
                explicit=True
        if not explicit and OBSERVE.search(clause) and (side==1 or left!=right):
            fixed[side].append((.90,asked,0,roles[side]))

    def pair(sides, reverse, allow_equal=False):
        ranked = {}
        for left_score,a,p,aw in sides[0]:
            for right_score,b,q,bw in sides[1]:
                if (not p and not q) or (a==b and (not allow_equal or p==q)) or (a>b and not reverse):
                    continue
                first,last=sorted((a,b))
                answer=elapsed(first,last,unit)
                quality=.47*(left_score+right_score)+.06*overlap(aw,bw)-.036*(a>b)
                proof=tuple(dict.fromkeys(x for x in (p,q) if x))
                key=(answer,proof)
                if key not in ranked or quality>ranked[key]:
                    ranked[key]=quality
        return sorted(((value,quality,proof) for (value,proof),quality in ranked.items()),key=lambda x:-x[1])

    reverse=bool(SYMMETRIC.search(question)) or bool(re.search(r"сразу после|после.*сколько", question))
    return {
        "ordered": pair(core,False),
        "direction": pair(core,reverse,True),
        "query_date": pair([a+b for a,b in zip(core,fixed)],reverse,True),
        "extended": pair([a+b for a,b in zip(full,fixed)],reverse,True),
    }


def choose(proposals, old, gate=None):
    if not proposals:
        return None
    answer, quality, proof = proposals[0]
    runner = next((p[1] for p in proposals if p[0]!=answer),0.)
    if gate and (quality<gate[0] or quality-runner<gate[1]):
        return None
    evidence = list(dict.fromkeys((*proof,*old["evidence"])))[:5]
    return {"answer":str(answer),"evidence":evidence}


def audit(use_window=False,use_constraints=False,use_announced=False,use_reports=False,use_anchors=False):
    output=OUT.with_name("calendar-clock-window-tail") if use_window else OUT
    if use_constraints:
        assert use_window
        output=OUT.with_name("calendar-clock-role-constraints")
    if use_announced:
        assert use_constraints
        output=OUT.with_name("calendar-clock-announced-months")
    if use_reports:
        assert use_window
        output=OUT.with_name("calendar-clock-publication-roles")
    if use_anchors:
        assert use_reports
        output=OUT.with_name("calendar-clock-seasonal-publications")
    output.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    retrieval=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    assert sha256(retrieval.read_bytes()).hexdigest()==json.loads(retrieval.with_name("metrics.json").read_text())["sha256"]
    dense=json.loads(retrieval.read_text())
    old_ranks=json.loads((story/"independent-story-ranks.json").read_text())
    if use_window:
        rank_file=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="local-window-retrieval")
        rank_data=rank_file.read_bytes()
        window_sha=sha256(rank_data).hexdigest()
        assert window_sha==json.loads(rank_file.with_name("metrics.json").read_bytes())["ranks_sha256"]
        window_lists=json.loads(rank_data)
    for filename in ("quantities.py","compact_pointer.py","split_by_ids.py"):
        sys.path.insert(0,str(next(INPUT.rglob(filename)).parent))
    sys.path.insert(0,str(data))
    from compact_pointer import events
    from quantities import dates
    from split_by_ids import reader_folds
    import score
    import submission

    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    questions=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    groups=read(data/"train_groups.csv").group.loc[train.index]
    base=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    previous={k:dict(answer=r.answer,evidence=list(map(int,r.evidence.split()))) for k,r in base.iterrows()}
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    times={p:date.fromisoformat(str(d)[:10]) for p,d in posts.date.items()}
    gold={g["id"]:g for g in score.load_gold([str(data/"train.csv")])}
    old_score={k:score.score_item(g,previous[k])["s"] for k,g in gold.items()}
    programs={}
    qualified={}
    month_scope={}
    report_scope={}
    report_anchors={}
    for row in questions.itertuples():
        scope=unit_of(row.unit)
        if row.answer_format!="number" or not scope or not ELAPSED.search(row.question.lower()):
            continue
        k=row.Index
        stable=list(dict.fromkeys(p for pair in zip(old_ranks[k]["raw"],dense[k]["dense"]) for p in pair))[:15]
        expanded=list(dict.fromkeys(p for pair in zip(old_ranks[k]["expansion"],dense[k]["adapted"]) for p in pair))[:15]
        programs[k]=evidence_roles(row,stable,posts,times,scope,(dates,events))
        programs[k]["wider"]=evidence_roles(row,expanded,posts,times,scope,(dates,events))["extended"]
        if use_window:
            order=window_lists[k]
            head=list(dict.fromkeys([*previous[k]["evidence"][:3],*order["background"]]))[:32]
            for name,ranking in (("window_control","background"),("whole_tail","whole"),("window_tail","window")):
                docs=list(dict.fromkeys([*head,*order[ranking],*order["background"]]))[:48]
                assert len(docs)==48
                programs[k][name]=evidence_roles(row,docs,posts,times,scope,(dates,events))["extended"]
            if use_constraints:
                docs=list(dict.fromkeys([*head,*order["window"],*order["background"]]))[:48]
                parts=events(row.question.lower().replace("ё","е"))
                roles=[role_constraint(s) for s in parts]
                ruled=parts[0]!=parts[1] and any(x for side in roles for x in side)
                qualified[k]=bool(ruled)
                programs[k]["role_constraints"]=(
                    evidence_roles(row,docs,posts,times,scope,(dates,events),constrain=True)["extended"] if ruled else []
                )
                if use_announced:
                    question=row.question.lower().replace("ё","е")
                    yrs=set(EVENT_YEAR.findall(question))
                    months=[r[0] for r in roles]
                    year=(int(next(iter(yrs))) if all(months) and months[0]!=months[1] and len(yrs)==1
                          and DECLARED_DATES.search(question) else None)
                    month_scope[k]=year is not None
                    programs[k]["announced_months"]=(
                        evidence_roles(row,docs,posts,times,scope,(dates,events),constrain=True,
                                       announced_year=year)["extended"] if year is not None else []
                    )
            if use_reports:
                left,right=events(row.question.lower().replace("ё","е"))
                roles=[report_role(s) for s in (left,right)]
                report_scope[k]=left!=right and all(r is not None for r in roles)
                programs[k]["publication_roles"]=(
                    evidence_roles(row,docs,posts,times,scope,(dates,events),publication_only=True)["extended"]
                    if report_scope[k] else []
                )
                if use_anchors:
                    prior=set(previous[k]["evidence"])
                    report_anchors[k]=report_scope[k] and any(season for season,_ in roles)
                    programs[k]["seasonal_publications"]=[
                        item for item in programs[k]["publication_roles"]
                        if report_anchors[k] and len(set(item[2]))==2 and set(item[2])<=prior
                    ]
    print("NTO_CLOCK_PACKED",len(programs),flush=True)

    summaries=defaultdict(lambda:np.zeros(6))
    modes=["ordered","direction","query_date","extended","wider"]
    if use_window:
        modes.extend(("window_control","whole_tail","window_tail"))
    preferred="window_tail" if use_window else "extended"
    if use_constraints:
        modes.append("role_constraints")
        preferred="role_constraints"
    if use_announced:
        modes.append("announced_months")
        preferred="announced_months"
    if use_reports:
        modes.append("publication_roles")
        preferred="publication_roles"
    if use_anchors:
        modes.append("seasonal_publications")
        preferred="seasonal_publications"
    arms={mode:base.copy() for mode in (*modes,"guarded")}
    gates=[(threshold,gap) for threshold in (.34,.45,.56,.67,.78) for gap in (.012,.035,.075,.12)]
    fit_folds=reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    fit_folds.append((np.arange(len(train)),np.arange(len(train),len(questions))))
    selected=[]
    for fit,held in fit_folds:
        keys=train.index[fit].intersection(programs)
        validation=[]
        for _,valid in GroupKFold(3).split(keys,groups=groups.loc[keys]):
            gains=dict.fromkeys(gates,0.)
            for k in keys[valid]:
                g=gold[k]
                for gate in gates:
                    pred=choose(programs[k][preferred],previous[k],gate)
                    if pred:
                        gains[gate]+=g["_w"]*(score.score_item(g,pred)["s"]-old_score[k])
            validation.append(gains)
        allowed=[gate for gate in gates if min(v[gate] for v in validation)>=0 and sum(v[gate]>0 for v in validation)>=2]
        gate=max(allowed,key=lambda x:sum(v[x] for v in validation)) if allowed else None
        selected.append(gate)
        for k in questions.index[held].intersection(programs):
            for mode,frame in arms.items():
                if mode=="guarded" and gate is None:
                    continue
                pred=choose(programs[k][mode if mode!="guarded" else preferred],previous[k],gate if mode=="guarded" else None)
                if pred:
                    frame.loc[k]=pred["answer"]," ".join(map(str,pred["evidence"]))

    report={"scope":{},"arms":{},"thresholds":selected}
    if use_window:
        report["window_sha256"]=window_sha
    if use_constraints:
        report["qualified"]={part:sum(qualified.get(k,False) for k in subset.index)
                             for part,subset in (("train",train),("test",test))}
    if use_announced:
        report["month_scope"]={part:sum(month_scope.get(k,False) for k in subset.index)
                               for part,subset in (("train",train),("test",test))}
    if use_reports:
        report["report_scope"]={part:sum(report_scope.get(k,False) for k in subset.index)
                                for part,subset in (("train",train),("test",test))}
    if use_anchors:
        report["report_anchor_scope"]={part:sum(bool(report_anchors.get(k,False)) for k in subset.index)
                                      for part,subset in (("train",train),("test",test))}
    for k,g in gold.items():
        if k not in programs:
            continue
        truth,_=score.norm(g["answer"],"number")
        refs=set(g["_G"])
        for mode,items in programs[k].items():
            good=[(value,proof) for value,_,proof in items if score.correct(float(value),truth,"number")]
            good_cited=any(proof and set(proof)<=refs for _,proof in good)
            best=[score.score_item(g,{"answer":str(a),"evidence":proof})["s"] for a,proof in good]
            values=np.array([1.,bool(good),good_cited,old_score[k],max([old_score[k],*best]),len(items)])
            labels=("all",g["level"],train.at[k,"unit"])
            if qualified.get(k):
                labels+=("qualified",)
            if month_scope.get(k):
                labels+=("announced_month_scope",)
            if report_scope.get(k):
                labels+=("report_scope",)
            if report_anchors.get(k):
                labels+=("report_anchor_scope",)
            for label in labels:
                summaries[label,mode]+=g["_w"]*values
    for (label,mode),(weight,hit,grounded,prior,oracle,pairs) in summaries.items():
        report["scope"].setdefault(label,{})[mode]={"value":100*hit/weight,"grounded":100*grounded/weight,
                                                   "base":100*prior/weight,"oracle":100*oracle/weight,"pairs":pairs/weight}
    for mode,frame in arms.items():
        parts={}
        for part,subset in (("train",train),("test",test)):
            path=output/f"{mode}-{part}.csv"
            out=frame.loc[subset.index]
            out.to_csv(path)
            if part=="test":
                assert out.index.equals(read(data/"sample_submission.csv").index)
            assert all(times[int(p)]<=date.fromisoformat(subset.at[k,"asked_at"]) for k,r in out.iterrows() for p in r.evidence.split())
            assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            parts[part]=dict(changed=int(out.ne(base.loc[subset.index]).any(axis=1).sum()),sha256=sha256(path.read_bytes()).hexdigest())
        results=[score.score_item(g,{"answer":frame.at[k,"answer"],"evidence":frame.at[k,"evidence"].split()}) for k,g in gold.items()]
        report["arms"][mode]=dict(S=score.total(results),parts=parts)
    def top_distinct(rows):
        first={}
        for row in rows:
            first.setdefault(row[0],row)
        return list(first.values())[:24]

    limited={k:{mode:top_distinct(rows) for mode,rows in views.items()} for k,views in programs.items()}
    raw=json.dumps(limited,sort_keys=True).encode()
    (output/"candidates.json").write_bytes(raw)
    report["candidate_sha256"]=sha256(raw).hexdigest()
    (output/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_CLOCK_AUDIT",{k:m["S"] for k,m in report["arms"].items()},flush=True)


if __name__=="__main__":
    audit()

"""Match measured quantities to the two years named in an arithmetic question."""
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


INPUT=Path("/kaggle/input")
OUT=Path("/kaggle/working")/"yearly-quantities"
YEAR=re.compile(r"(?<!\d)(20\d\d)(?!\d)")
TREND=re.compile(r"вырос|рост|увелич|подня|сниз|сократ|уменьш|упал|измен")
DECREASE=re.compile(r"сниз|сократ|уменьш|упал")
INCREASE=re.compile(r"вырос|рост|увелич|подня")
DIFF=re.compile(r"на сколько|насколько|разниц|отлич")
RATIO=re.compile(r"во сколько раз|отношени")
SUM=re.compile(r"сумм|вместе|слож|суммарн|суммарно")
FUTURE=re.compile(r"планиру|намеч|ожида|должн|прогноз|заплан")
FAMILIES={
    "money":r"руб|₽|копеек", "person":r"человек|жител|посетител|пассажир|участник|турист",
    "area":r"кв\.?\s*м|м²|гектар", "distance":r"километр|\bкм\b", "mass":r"\bтонн|килограмм|\bкг\b",
    "percent":r"%|процент", "duration":r"дней|день|месяц|\bлет\b|\bчас\b",
}


def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def unique(ids):
    return list(dict.fromkeys(ids))


def operation(question,unit):
    if RATIO.search(question):
        return "ratio"
    if TREND.search(question) and ("%" in unit or "процент" in unit) and "пункт" not in unit:
        return "relative"
    if SUM.search(question):
        return "sum"
    if DIFF.search(question) or TREND.search(question):
        return "difference"


def years(question):
    labels=list(dict.fromkeys(int(m[1]) for m in YEAR.finditer(question)))
    if len(labels)==1 and re.search(r"прошл[\w]+\s+год|предыдущ[\w]+\s+год|годом ранее",question):
        labels.append(labels[0]-1)
    return sorted(labels) if len(labels)==2 else None


def family(text):
    return next((name for name,rx in FAMILIES.items() if re.search(rx,text)),None)


def feats(row,ids,posts,times,tools,published_only=False):
    stems,quantities=tools
    text=row.question.lower().replace("ё","е")
    unit=row.unit.lower()
    ref=set(stems(YEAR.sub(" ",text)))
    old_year,new_year=years(text)
    op=operation(text,unit)
    same_family=family(unit) if op not in ("ratio","relative") else None
    cutoff=date.fromisoformat(row.asked_at)
    direction=-1 if DECREASE.search(text) else 1 if INCREASE.search(text) else 0
    newest_first=text.find(str(new_year))<text.find(str(old_year)) if str(old_year) in text else True
    pool=defaultdict(list)
    for rank,pid in enumerate(ids):
        pub=times[pid]
        assert pub<=cutoff
        article=posts.at[pid,"text"].lower().replace("ё","е").translate(str.maketrans({"\xa0":" ","\u202f":" ","\u2009":" "}))
        token=stems(article)
        context_overlap=len(ref&token)/max(1,len(ref))
        if context_overlap<.16:
            continue
        for value,a,b in quantities(article,unit):
            if not np.isfinite(value) or abs(value)>1e11 or (1900<=value<=2100 and YEAR.fullmatch(article[a:b])):
                continue
            left,right=max(0,a-100),min(len(article),b+100)
            local=article[left:right]
            anchor=[(abs(left+m.start()-a),int(m[1])) for m in YEAR.finditer(local)]
            anchor.sort()
            explicit=bool(anchor and anchor[0][0]<65 and (len(anchor)==1 or anchor[1][0]>anchor[0][0]+5))
            year=pub.year if published_only or not explicit else anchor[0][1]
            if year not in (old_year,new_year):
                continue
            if not published_only and not explicit and anchor:
                continue
            measured=family(article[max(0,a-8):b+26])
            if same_family and measured and measured!=same_family:
                continue
            local_terms=stems(YEAR.sub(" ",local))
            close=len(ref&local_terms)/max(1,len(ref))
            quality=.51*close+.22*context_overlap+.13*explicit+.10*(measured is not None)+.04/(1+rank)
            if FUTURE.search(local) and not FUTURE.search(text):
                quality-=.10
            if quality>=.22:
                pool[year].append((value,pid,quality,local_terms,measured,explicit))
    slots=[]
    for year in (old_year,new_year):
        seen={}
        for v,p,prob,loc,metric,explicit in sorted(pool[year],key=lambda x:-x[2]):
            seen.setdefault((v,p),(v,p,prob,loc,metric,explicit))
        slots.append(list(seen.values())[:18])
    results={}
    for x,p,px,l,lu,le in slots[0]:
        for y,q,py,r,ru,rexp in slots[1]:
            if (lu and ru and lu!=ru) or (same_family is not None and lu!=same_family and ru!=same_family):
                continue
            if direction and direction*(y-x)<0:
                continue
            if not (le or rexp) and not published_only:
                continue
            if op=="sum":
                answer=x+y
            elif op=="difference":
                answer=abs(y-x)
            elif x>0 and y>0:
                if op=="relative":
                    answer=(abs(y-x)/x)*100
                elif "отношени" in text and "во сколько" not in text:
                    answer=y/x if newest_first else x/y
                else:
                    answer=max(x,y)/min(x,y)
            else:
                continue
            common=len(l&r)/max(1,min(len(l),len(r)))
            weight=.55*min(px,py)+.24*max(px,py)+.17*common+.04*(le and rexp)
            if common<.10:
                continue
            a=format(answer,".9g") if answer!=int(answer) else str(int(answer))
            before=results.get(a)
            if before is None or weight>before[0]:
                results[a]=(weight,unique([p,q]))
    return sorted(((a,*v) for a,v in results.items()),key=lambda x:(-x[1],x[0]))[:12]


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    path=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    sig=json.loads(path.with_name("metrics.json").read_text())["sha256"]
    assert sha256(path.read_bytes()).hexdigest()==sig
    new=json.loads(path.read_text())
    raw=json.loads((story/"independent-story-ranks.json").read_text())
    sys.path[:0]=[str(data),str(next(INPUT.rglob("focus_grounding.py")).parent),str(next(INPUT.rglob("split_by_ids.py")).parent)]
    import score
    import submission
    from focus_grounding import quantity_spans,stems
    from split_by_ids import reader_folds
    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    qs=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    groups=read(data/"train_groups.csv").group.loc[train.index]
    base=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    times={p:date.fromisoformat(str(v)) for p,v in posts.date.items()}
    assert set(qs.index)==set(base.index)==set(raw)==set(new)
    gold={g["id"]:g for g in score.load_gold([str(data/"train.csv")])}
    variants={}
    for row in qs.itertuples():
        question=row.question.lower()
        if row.answer_format!="number" or not years(question) or not operation(question,row.unit.lower()):
            continue
        k=row.Index
        old=raw[k]["raw"][:20]
        expanded=unique(p for pair in zip(raw[k]["expansion"],new[k]["adapted"]) for p in pair)[:20]
        variants[k]={"publication":feats(row,expanded,posts,times,(stems,quantity_spans),True),
                     "raw":feats(row,old,posts,times,(stems,quantity_spans)),
                     "typed":feats(row,expanded,posts,times,(stems,quantity_spans))}
    payload=json.dumps(variants,sort_keys=True).encode()
    (OUT/"candidates.json").write_bytes(payload)
    print("NTO_YEAR_READY",len(variants),sum(bool(v["typed"]) for v in variants.values()),flush=True)

    reference={k:dict(answer=r.answer,evidence=list(map(int,r.evidence.split()))) for k,r in base.iterrows()}
    old_scores={k:score.score_item(g,reference[k]) for k,g in gold.items()}
    frames={a:base.copy() for a in ("publication","typed","guarded")}
    grid=[(p,m) for p in (.30,.37,.45,.53,.62) for m in (.025,.07,.13)]
    choices=[]

    def pick(k,candidates,rule):
        if not candidates:
            return None
        answer,weight,ids=candidates[0]
        if rule and (weight<rule[0] or len(candidates)>1 and weight-candidates[1][1]<rule[1]):
            return None
        return dict(answer=answer,evidence=unique([*ids,*reference[k]["evidence"]])[:5])

    folds=reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(qs))))
    for fit,held in folds:
        idx=train.index[fit].intersection(list(variants))
        gains=[]
        if len(set(groups.loc[idx]))>=2:
            for _,val in GroupKFold(2).split(idx,groups=groups.loc[idx]):
                summed=Counter()
                for k in idx[val]:
                    for rule in grid:
                        alternative=pick(k,variants[k]["raw"],rule)
                        if alternative:
                            delta=score.score_item(gold[k],alternative)["s"]-old_scores[k]["s"]
                            summed[rule]+=gold[k]["_w"]*delta
                gains.append(summed)
        allowed=[r for r in grid if gains and min(g[r] for g in gains)>0]
        selected=max(allowed,key=lambda r:sum(g[r] for g in gains)) if allowed else None
        choices.append(selected)
        for k in qs.index[held].intersection(list(variants)):
            for name in frames:
                if name=="guarded" and selected is None:
                    continue
                result=pick(k,variants[k][name if name!="guarded" else "typed"],selected if name=="guarded" else None)
                if result:
                    frames[name].loc[k]=result["answer"]," ".join(map(str,result["evidence"]))

    stats=dict(retrieval_sha256=sig,candidate_sha256=sha256(payload).hexdigest(),folds=choices,
               baseline=score.total(list(old_scores.values())),variants={},coverage={})
    scope=[k for k in train.index if k in variants]
    for name in ("publication","typed"):
        matches=[]
        for k in scope:
            options=variants[k][name]
            answer=score.norm(gold[k]["answer"],"number")[0]
            count=any(score.correct(float(a),answer,"number") for a,*_ in options)
            matches.append([bool(options),count])
        stats["coverage"][name]=dict(n=len(scope),proposed=sum(x[0] for x in matches),hit=sum(x[1] for x in matches))
    for name,pred in frames.items():
        r=dict(S=score.total([score.score_item(gold[k],dict(answer=pred.at[k,"answer"],evidence=pred.at[k,"evidence"].split())) for k in train.index]),files={})
        for part,frame in (("train",train),("test",test)):
            output=OUT/f"{name}-{part}.csv"
            saved=pred.loc[frame.index]
            assert all(times[int(p)]<=date.fromisoformat(frame.at[k,"asked_at"]) for k,row in saved.iterrows() for p in row.evidence.split())
            saved.to_csv(output)
            assert not submission.validate_rows(submission.read_csv(output,["qid","answer","evidence"],exact=True),
                  submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            if part=="test":
                assert saved.index.equals(read(data/"sample_submission.csv").index)
            r["files"][part]=dict(changes=int(saved.ne(base.loc[frame.index]).any(axis=1).sum()),sha256=sha256(output.read_bytes()).hexdigest())
        stats["variants"][name]=r
    (OUT/"metrics.json").write_text(json.dumps(stats,indent=2))
    print("NTO_YEAR_RESULT",stats["coverage"],{a:v["S"] for a,v in stats["variants"].items()},flush=True)


if __name__=="__main__":
    main()

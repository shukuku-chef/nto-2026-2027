"""Rank citations by whether they are needed for a concrete numeric proof."""
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits


INPUT=Path("/kaggle/input")
OUT=Path("/kaggle/working")/"numeric-evidence-dependencies"
SEED=7214
REPORT=re.compile(r"публикац|опубликов|сообщ|рассказ|написа|объяв")
INTERVAL=re.compile(r"между|прош[лё]|с момента|со дня|от момента|с начала|срок")
DIFF=re.compile(r"разниц|насколько|на сколько|на какое число")
RATIO=re.compile(r"во сколько раз|отношение")
SUM=re.compile(r"в сумме|вместе|суммарно|сумма|сложить|всего.*(?:два|оба|две)")
NO_PROOF=np.zeros(8,np.float32)


def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def load_json(path):
    return json.loads(path.read_text())


def unique(ids):
    return list(dict.fromkeys(ids))


def overlap(ref,text):
    return len(ref&text)/max(1,len(ref))


def unit_calendar(unit):
    if unit in ("days","дни","дней","день","дня","суток","сутки"):
        return "days"
    if unit.startswith("недел") or unit=="weeks":
        return "weeks"
    if "месяц" in unit or unit=="months":
        return "months"
    if unit in ("лет","года","год","years"):
        return "years"


def duration(a,b,unit):
    if a>b:
        a,b=b,a
    if unit in ("days","weeks"):
        days=(b-a).days
        return days if unit=="days" else days//7
    months=(b.year-a.year)*12+b.month-a.month-(b.day<a.day)
    return months if unit=="months" else months//12


def close(target,value):
    return abs(target-value)<=max(1e-8,abs(target)*.001)


def witnesses(row,answer,ids,posts,times,tools):
    stems,quantities,dates,roles,unit_rules=tools
    q=row.question.lower().replace("ё","е")
    scope=stems(q)
    left,right=map(stems,roles(q))
    wants_report=bool(REPORT.search(q))
    when=date.fromisoformat(row.asked_at)
    temporal=unit_calendar(row.unit.lower().strip()) if INTERVAL.search(q) else None
    want_arithmetic=bool(DIFF.search(q) or RATIO.search(q) or SUM.search(q))
    normalized=row.unit.lower()
    unit=next((v for k,v in unit_rules.items() if k in normalized),None)
    candidates=[]
    node_counts=Counter()
    direct={}
    edges={}

    def add_edge(a,b,value,kind):
        identity=tuple(sorted((a,b)))
        if value>edges.get(identity,(-1.,0))[0]:
            edges[identity]=(float(value),kind)

    for pos,pid in enumerate(ids):
        pub=times[pid]
        assert pub<=when
        text=posts.at[pid,"text"].lower().replace("\xa0"," ").replace("ё","е")
        whole=stems(text)
        coverage=overlap(scope,whole)
        seen=set()
        if row.answer_format=="date" or temporal:
            for value,start,kind in dates(text,pub):
                if value>when or kind in (4,5) or abs((value-pub).days)>850 or (value,kind) in seen:
                    continue
                seen.add((value,kind))
                if kind==0:
                    context=whole
                    shrink=.75 if not wants_report else 1.
                else:
                    context=stems(text[max(0,start-85):start+100])
                    shrink=1.
                strength=shrink*(.52*overlap(scope,context)+.27*coverage+.21/(3+pos))
                if row.answer_format=="date" and value==answer:
                    add_edge(pid,pid,strength,1)
                    direct[pid]=max(direct.get(pid,0.),strength)
                if temporal and strength>=.12:
                    candidates.append((value,pid,strength,overlap(left,context),overlap(right,context),kind))
                    node_counts[pid]+=1
        if row.answer_format=="number" and not temporal:
            spans=sorted(quantities(text,normalized),key=lambda x:x[1])
            for value,lo,hi in spans:
                if (value,lo) in seen:
                    continue
                seen.add((value,lo))
                context=stems(text[max(0,lo-85):hi+85])
                measured=bool(unit is None or re.search(unit,text[max(0,lo-7):hi+25]))
                strength=.54*overlap(scope,context)+.24*coverage+.13*measured+.09/(2+pos)
                if close(answer,value):
                    add_edge(pid,pid,strength,1)
                    direct[pid]=max(direct.get(pid,0.),strength)
                if want_arithmetic and measured and strength>=.24:
                    candidates.append((value,pid,strength,overlap(left,context),overlap(right,context),0))
                    node_counts[pid]+=1

    if row.answer_format=="number" and (temporal or want_arithmetic):
        candidates=sorted(candidates,key=lambda x:-x[2])[:65]
        for (x,a,sa,al,ar,ak),(y,b,sb,bl,br,bk) in combinations(candidates,2):
            if x==y and (temporal or DIFF.search(q)):
                continue
            if temporal:
                values=[duration(x,y,temporal)]
            else:
                values=[]
                if DIFF.search(q):
                    values.append(abs(x-y))
                if RATIO.search(q) and min(x,y)>0:
                    values.append(max(x,y)/min(x,y))
                if SUM.search(q):
                    values.append(x+y)
            if not any(close(answer,f) for f in values):
                continue
            complement=max(min(al,br),min(ar,bl))
            score=.64*min(sa,sb)+.20*max(sa,sb)+.16*complement
            add_edge(a,b,score,2 if temporal else 3)

    incidence=defaultdict(list)
    for (a,b),value in edges.items():
        incidence[a].append((b,*value))
        if a!=b:
            incidence[b].append((a,*value))
    strongest=max((v[0] for v in edges.values()),default=0.)
    node_features={}
    for pid in ids:
        touched=incidence[pid]
        if not touched:
            node_features[pid]=NO_PROOF
            continue
        max_pair=max((s for p,s,k in touched if p!=pid),default=0.)
        best_without=max((s for pair,(s,k) in edges.items() if pid not in pair),default=0.)
        best_with=max(s for _,s,_ in touched)
        node_features[pid]=np.array([direct.get(pid,0.),max_pair,best_with,strongest-best_without,
              len(touched)/max(1,node_counts[pid]),np.log1p(len(touched)),
              float(any(k==2 for _,s,k in touched)),float(any(k==3 for _,s,k in touched))],dtype=np.float32)
    return node_features


def packet(row,answer,refs,rank_lists,posts,times,tools):
    dates=[{p:i for i,p in enumerate(ids)} for ids in rank_lists]
    ids=unique([*refs,*(p for rank in rank_lists for p in rank)])
    current={p:i for i,p in enumerate(refs)}
    query=tools[0](row.question)
    proof=witnesses(row,answer,ids,posts,times,tools)
    held=date.fromisoformat(row.asked_at)
    values=[]
    for pid in ids:
        assert times[pid]<=held
        text=posts.at[pid,"text"]
        freq=[1/(1+rank[pid]) if pid in rank else 0. for rank in dates]
        values.append([1/(1+current[pid]) if pid in current else 0.,pid in current,
                       *freq,sum(f>0 for f in freq),overlap(query,tools[0](text)),
                       np.log1p((held-times[pid]).days),row.answer_format=="date",*proof[pid]])
    return ids,np.asarray(values,dtype=np.float32)


def train_model(ids,packets,gold,include_proof):
    data=[]
    y=[]
    w=[]
    for k in ids:
        p,x=packets[k]
        label=np.isin(p,gold[k]["_G"])
        data.append(x if include_proof else x[:,:-len(NO_PROOF)])
        y.extend(label)
        w.extend(np.where(label,2.,1.)*np.sqrt(gold[k]["_w"])/len(label))
    return HistGradientBoostingClassifier(max_iter=96,max_leaf_nodes=15,min_samples_leaf=35,
           learning_rate=.055,l2_regularization=2.,random_state=SEED).fit(np.vstack(data),y,sample_weight=np.asarray(w)*100)


def propose(model,data,old,margin,proof=True):
    ids,x=data
    p=model.predict_proba(x if proof else x[:,:-len(NO_PROOF)])[:,1]
    prob=dict(zip(ids,p))
    eligible=[j for j,doc in enumerate(ids) if doc not in old and (not proof or x[j,-len(NO_PROOF)+2]>0)]
    if not eligible:
        return old
    new=ids[max(eligible,key=lambda j:p[j])]
    pos=next((j for j,doc in enumerate(old) if prob[new]>prob.get(doc,0.)+margin),len(old))
    if pos>=5 or prob[new]<.30:
        return old
    return unique([*old[:pos],new,*old[pos:]])[:5]


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    contrast=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    expected=load_json(contrast.with_name("metrics.json"))["sha256"]
    assert sha256(contrast.read_bytes()).hexdigest()==expected
    raw=load_json(story/"independent-story-ranks.json")
    extra=load_json(contrast)
    for name in ("focus_grounding.py","quantities.py","compact_pointer.py","split_by_ids.py"):
        sys.path.insert(0,str(next(INPUT.rglob(name)).parent))
    sys.path.insert(0,str(data))
    from focus_grounding import stems,quantity_spans,unit_rules
    from quantities import dates
    from compact_pointer import events
    from split_by_ids import reader_folds
    import score
    import submission
    tools=(stems,quantity_spans,dates,events,unit_rules)
    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    qs=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    groups=read(data/"train_groups.csv").group.loc[train.index]
    gold={g["id"]:g for g in score.load_gold([str(data/"train.csv")])}
    base=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    times={p:date.fromisoformat(str(d)) for p,d in posts.date.items()}
    assert set(qs.index)==set(base.index)==set(raw)==set(extra)
    prior={k:list(map(int,v.split())) for k,v in base.evidence.items()}
    kind=("number","date")
    packs={}
    for row in qs.itertuples():
        k=row.Index
        a=base.at[k,"answer"]
        if row.answer_format not in kind or a in score.SPECIAL:
            continue
        value=float(a.replace(",",".")) if row.answer_format=="number" else date.fromisoformat(a)
        if isinstance(value,float) and not np.isfinite(value):
            continue
        paths=(raw[k]["raw"][:20],extra[k]["dense"][:20])
        live=(raw[k]["expansion"][:20],extra[k]["adapted"][:20])
        packs[k]=(packet(row,value,prior[k],paths,posts,times,tools),packet(row,value,prior[k],live,posts,times,tools))
    standard={k:v[0] for k,v in packs.items()}
    print("NTO_NUMERIC_EVIDENCE_READY",len(packs),flush=True)
    before={k:score.score_item(item,dict(answer=base.at[k,"answer"],evidence=prior[k])) for k,item in gold.items()}
    arms={s:base.copy() for s in ("no_proof","with_proof","guarded")}
    folds=reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(qs))))
    choices=[]
    grid=(.05,.10,.18,.26,.38)
    for fold,(fit,held) in enumerate(folds):
        ids=train.index[fit].intersection(list(packs))
        gains=[]
        for inner,valid in GroupKFold(2).split(ids,groups=groups.loc[ids]):
            model=train_model(ids[inner],standard,gold,True)
            deltas=Counter()
            for k in ids[valid]:
                for margin in grid:
                    refs=propose(model,standard[k],prior[k],margin)
                    value=score.score_item(gold[k],dict(answer=base.at[k,"answer"],evidence=refs))["s"]
                    deltas[margin]+=gold[k]["_w"]*(value-before[k]["s"])
            gains.append(deltas)
        allowed=[m for m in grid if min(d[m] for d in gains)>0]
        margin=max(allowed,key=lambda t:sum(d[t] for d in gains)) if allowed else None
        choices.append(margin)
        spec=train_model(ids,standard,gold,True)
        plain=train_model(ids,standard,gold,False)
        for k in qs.index[held].intersection(list(packs)):
            pool=packs[k][1]
            for name,m,proof,conf in (("no_proof",plain,False,.10),("with_proof",spec,True,.10),("guarded",spec,True,margin)):
                if conf is not None:
                    ev=propose(m,pool,prior[k],conf,proof)
                    arms[name].at[k,"evidence"]=" ".join(map(str,ev))
        print("NTO_NUMERIC_EVIDENCE_FOLD",fold,margin,flush=True)

    stats={"source_sha256":expected,"choices":choices,"baseline":score.total([before[k] for k in train.index]),"arms":{}}
    for name,frame in arms.items():
        after=[score.score_item(gold[k],dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split())) for k in train.index]
        blocks=defaultdict(lambda:np.zeros(2))
        for a,b in zip((before[k] for k in train.index),after,strict=True):
            blocks[groups.at[a["qid"]]]+=a["w"]*np.array([b["s"]-a["s"],1.])
        blocks=np.array(list(blocks.values()))
        sample=blocks[np.random.default_rng(SEED).integers(0,len(blocks),(2500,len(blocks)))].sum(1)
        result={"S":score.total(after),"paired_ci":np.quantile(100*sample[:,0]/sample[:,1],[.025,.975]).tolist(),"files":{}}
        for part,subset in (("train",train),("test",test)):
            csv=OUT/f"{name}-{part}.csv"
            saved=frame.loc[subset.index]
            assert saved.answer.equals(base.loc[subset.index,"answer"])
            assert all(times[int(p)]<=date.fromisoformat(subset.at[k,"asked_at"]) for k,r in saved.iterrows() for p in r.evidence.split())
            saved.to_csv(csv)
            assert not submission.validate_rows(submission.read_csv(csv,["qid","answer","evidence"],exact=True),
                  submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            if part=="test":
                assert saved.index.equals(read(data/"sample_submission.csv").index)
            result["files"][part]=dict(changes=int(saved.evidence.ne(base.loc[subset.index,"evidence"]).sum()),sha256=sha256(csv.read_bytes()).hexdigest())
        stats["arms"][name]=result
    (OUT/"metrics.json").write_text(json.dumps(stats,indent=2))
    print("NTO_NUMERIC_EVIDENCE_S",{name:s["S"] for name,s in stats["arms"].items()},flush=True)


if __name__=="__main__":
    with threadpool_limits(3):
        main()

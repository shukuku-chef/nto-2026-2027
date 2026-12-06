"""Use the unit printed after two coordinated amounts when interpreting the first."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/shared-quantity-units")
NUMBER = re.compile(r"(?<![\w.,])[-+−]?\d+(?:[ \xa0\u202f]\d{3}(?!\d))*(?:[.,]\d+)?")
SCALE = re.compile(r"^\s*(тыс\.?|тысяч\w*|млрд\.?|миллиард\w*|млн\.?|миллион\w*)(?!\w)")
UNITS = (
    ("rub_m2",r"руб(?:л\w*|\.)?\s*(?:/|за)\s*(?:кв\.?\s*м\w*|м[²2])"),
    ("rub",r"рубл\w*|руб\.?|₽"),
    ("people",r"человек\w*|люде\w*|жител\w*|участник\w*|сотрудник\w*"),
    ("volume",r"куб\.?\s+м\w*|кубомет\w*|м[³3]"),
    ("area",r"квадратн\w*\s+метр\w*|кв\.?\s*м(?!\w)|м[²2]"),
    ("points",r"балл\w*|очк\w*"),
    ("medals",r"медал\w*"),
    ("fraction",r"процентн\w*\s+пункт\w*|процент\w*|%"),
    ("tonnes",r"тонн\w*"),
    ("quantity",r"объект\w*|площадок|площадк\w*|мест\w*|дом\w*|поезд\w*"),
)
UNIT_RX = [(name,re.compile(r"^\s*(?:"+pattern+r")(?!\w)")) for name,pattern in UNITS]
CONNECT = re.compile(r"^\s*(до|на|и|вместо|против|по\s+сравнению\s+с|,\s*а\s+потом)\s*$")
PREVIOUS = re.compile(r"\b(?:с|от)\s*$")
DOWN = re.compile(r"сниз|уменьш|сократ|упал|пониз|дешев|меньш")
UP = re.compile(r"повы|увелич|вырос|подня|рост|дороже|больш")
CHANGE = re.compile(r"сниз|уменьш|сократ|упал|повы|увелич|вырос|подня|измен|стал[оиа]?|было|рост|паден")
BOUND_CHANGE = re.compile(r"\b(?:сниз|уменьш|сократ|упал|повы|увелич|вырос|подня|измен|"
                          r"стал[оиа]?\b|было\b|рост(?:а|у|ом|е)?\b|паден)")
DIFF = re.compile(r"разниц|насколько|на сколько|на какое число")
RATIO = re.compile(r"во сколько раз|отношени")
SUM = re.compile(r"в сумме|вместе|суммарн|слож|сумма|совокупн")
TOKEN = re.compile(r"[а-яa-z0-9]{3,}")
STOP = set("что как это этот эта эти его ее они для была было были или при где когда сколько какой какая какие уже между если имеет есть над еще нет так тех тот том кто оба году года время после перед ответ верно архив архиве публикация публикации новость новости сообщении известно состояние статус сколько рублей раз процентов пунктов".split())
FARE = re.compile(r"билет|тариф|проезд|переправ")
UNIT_PRICE = re.compile(r"цен[ауыо]|стои(?:т|л|мост)|тариф|за\s+(?:один|одного|билет|проезд)")
AGGREGATE = re.compile(r"выручк|оборот|потрат\w*|собрал\w*|суммарн|общ\w+\s+стоимост|бюджет")
ONE_WAY = re.compile(r"в\s+одну\s+сторону|в\s+один\s+конец|без\s+обратн")
ROUND_TRIP = re.compile(r"в\s+обе\s+стороны|в\s+оба\s+конца|туда\s+и\s+обратно")
CLAUSE_BREAK = re.compile(r"[;!?\n]|\.(?=\s|$)")


def read(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid",verify_integrity=True)


def terms(text):
    return {w[:5] for w in TOKEN.findall(text) if w not in STOP}


def measure(text):
    scale=SCALE.match(text)
    if scale:
        value=scale[1]
        factor=1e9 if value.startswith(("млрд","миллиард")) else 1e6 if value.startswith(("млн","миллион")) else 1e3
    else:
        factor=1.
    offset=scale.end() if scale else 0
    for family,pattern in UNIT_RX:
        word=pattern.match(text[offset:])
        if word:
            return factor,family,offset+word.end()
    return factor,None,offset


def request(question,unit,bounded=False):
    goal=measure(unit)
    change=BOUND_CHANGE if bounded else CHANGE
    if RATIO.search(question):
        return "ratio",goal
    if change.search(question) and goal[1]=="fraction" and "пункт" not in unit:
        return "relative",goal
    if SUM.search(question):
        return "sum",goal
    if DIFF.search(question) or change.search(question):
        return "difference",goal
    return None,goal


def raw_number(match):
    return float(re.sub(r"\s","",match[0]).replace("−","-").replace(",","."))


def value_of(op,first,last,question,reversed_pair):
    if reversed_pair:
        first,last=last,first
    if op=="sum":
        return first+last
    direction=-1 if DOWN.search(question) else 1 if UP.search(question) else 0
    signed=last-first
    if direction and direction*signed<0 and op!="ratio":
        return None
    if op=="difference":
        return signed if "со знаком" in question else abs(signed)
    if first<=0 or last<=0:
        return None
    if op=="relative":
        change=signed if "со знаком" in question else abs(signed)
        return 100*change/first
    return max(first,last)/min(first,last)


def combinations(text,question,requested,allow_shared):
    op,(target_scale,target_unit,_)=requested
    if op is None:
        return
    found=list(NUMBER.finditer(text))
    for a,b in zip(found,found[1:]):
        v1,v2=raw_number(a),raw_number(b)
        if max(abs(v1),abs(v2))>1e13:
            continue
        bridge=text[a.end():b.start()]
        f1,u1,end=measure(bridge)
        link=CONNECT.fullmatch(bridge[end:])
        if not link:
            continue
        f2,u2,_=measure(text[b.end():b.end()+65])
        first_label=text[max(0,a.start()-40):a.start()]
        before=bool(PREVIOUS.search(first_label))
        prev_new=link[1] in ("до","вместо","против","по сравнению с",", а потом")
        if link[1]=="на" and not before:
            continue
        span=text[max(0,a.start()-110):b.end()+115]
        if link[1] in ("до","на") and (not before or (not CHANGE.search(span) and op in ("relative","difference"))):
            continue
        if op=="relative" and not prev_new:
            continue
        if u1 and u2 and u1!=u2:
            continue
        inherited=allow_shared and bool(u1)!=bool(u2)
        if inherited:
            if u1 is None:
                f1,u1=(f2 if f1==1. else f1),u2
            else:
                f2,u2=(f1 if f2==1. else f2),u1
        if not (u1 or u2):
            continue
        if target_unit and target_unit!="fraction" and (u1 or u2)!=target_unit:
            continue
        if op=="difference" and target_unit=="fraction" and (u1 or u2)!="fraction":
            continue
        if not inherited and (u1 is None or u2 is None) and (f1!=f2 or f2!=1.):
            continue
        reverse=link[1] in ("вместо","против","по сравнению с")
        result=value_of(op,v1*f1,v2*f2,question,reverse)
        if result is None or not math.isfinite(result):
            continue
        if op in ("sum","difference"):
            result/=target_scale
        if abs(result)>1e13:
            continue
        yield format(result,".10g"),span,inherited,prev_new,u1 is not None and u2 is not None


def collect(row,ids,posts,times,shared,allow_literal=False,price_roles=False,bounded_change=False):
    question=row.question.lower().replace("ё","е")
    ask=terms(question)
    required=request(question,row.unit.lower(),bounded=bounded_change or price_roles)
    fare=price_roles and required[0] is None and required[1][1]=="rub" and bool(FARE.search(question))
    direction=ONE_WAY if ONE_WAY.search(question) else ROUND_TRIP if ROUND_TRIP.search(question) else None
    results={}
    for rank,p in enumerate(ids):
        assert times[p]<=row.asked_at
        text=posts.at[p,"text"].lower().replace("ё","е")
        readings=[(*item,0.,False) for item in combinations(text,question,required,shared)]
        if allow_literal and required[0] is None:
            target_scale,target_unit,_=required[1]
            for hit in NUMBER.finditer(text):
                factor,family,end=measure(text[hit.end():hit.end()+54])
                if family!=target_unit:
                    continue
                context=text[max(0,hit.start()-115):hit.end()+end+92]
                if family=="quantity" and not terms(row.unit.lower())&terms(text[hit.end():hit.end()+end]):
                    continue
                value=raw_number(hit)*factor/target_scale
                if math.isfinite(value) and abs(value)<1e13:
                    bonus,exact=0.,False
                    if fare:
                        left=CLAUSE_BREAK.split(text[max(0,hit.start()-115):hit.start()])[-1]
                        right=CLAUSE_BREAK.split(text[hit.end():hit.end()+92],maxsplit=1)[0]
                        clause=left+" "+right
                        if AGGREGATE.search(clause):
                            continue
                        exact=bool(direction and direction.search(clause))
                        opposite=ROUND_TRIP if direction is ONE_WAY else ONE_WAY
                        if direction and not exact and opposite.search(clause):
                            continue
                        priced=bool(UNIT_PRICE.search(clause))
                        bonus=.12*priced+.24*exact
                        exact=exact and priced
                    readings.append((format(value,".10g"),context,False,False,True,bonus,exact))
        for value,slice_,inherited,ordered,both,bonus,exact in readings:
            overlap=len(ask&terms(slice_))/max(1,len(ask))
            if allow_literal and overlap<.14 and not exact:
                continue
            quality=.68*overlap+.16*ordered+.11*both+.10/(1+rank)-.015*inherited+bonus
            previous=results.get(value)
            if previous is None or quality>previous[0]:
                results[value]=(quality,int(p),inherited)
    return sorted(((a,*v) for a,v in results.items()),key=lambda x:-x[1])[:16]


def typed_index(posts):
    results=defaultdict(list)
    for pos,text in enumerate(posts.text):
        text=text.lower().replace("ё","е")
        known=set()
        for m in NUMBER.finditer(text):
            _,family,_=measure(text[m.end():m.end()+54])
            if family:
                known.add(family)
        for family in known:
            results[family].append(pos)
    return {family:np.asarray(ids,dtype=int) for family,ids in results.items()}


def targeted(row,ids,posts,published,queries,docs,typed,index):
    _,(_,family,_)=request(row.question.lower(),row.unit.lower())
    available=typed.get(family,np.array([],dtype=int))
    available=available[published[available]<=np.datetime64(row.asked_at)]
    if not len(available):
        return ids
    score=docs[available]@queries[index]
    take=min(60,len(available))
    pos=np.argpartition(-score,take-1)[:take]
    ask=terms(row.question.lower().replace("ё","е"))
    order=sorted(pos,key=lambda j:(-.76*float(score[j])-.24*len(ask&terms(
                 posts.text.iloc[available[j]].lower().replace("ё","е")))/max(1,len(ask)),int(available[j])))
    extra=list(map(int,posts.index[available[order[:13]]]))
    return list(dict.fromkeys([*ids[:5],*extra,*ids[5:]]))[:len(ids)]


def predict(k,proposals,base,method,margin=0.,threshold=0.):
    options=proposals[k][method]
    if not options:
        return None
    response,strength,p,_=options[0]
    runner=options[1][1] if len(options)>1 else 0.
    if strength<threshold or strength-runner<margin:
        return None
    refs=list(dict.fromkeys([p,*base[k]["evidence"]]))[:5]
    return dict(answer=response,evidence=refs)


def run(global_search=False,use_window=False,use_descriptor=False,price_roles=False,check_boundaries=False):
    global OUT
    typed_search=global_search or use_window or use_descriptor
    if global_search:
        OUT=OUT.with_name("quantity-typed-retrieval")
    if use_window:
        OUT=OUT.with_name("quantity-window-tail")
    if use_descriptor:
        OUT=OUT.with_name("quantity-descriptor-bridge")
    if price_roles:
        assert use_descriptor
        OUT=OUT.with_name("quantity-descriptor-prices")
    if check_boundaries:
        assert use_window and not use_descriptor
        OUT=OUT.with_name("quantity-operation-boundaries")
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    fresh=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    expected=json.loads(fresh.with_name("metrics.json").read_text())["sha256"]
    assert sha256(fresh.read_bytes()).hexdigest()==expected
    learned=json.loads(fresh.read_bytes())
    old_ranks=json.loads((story/"independent-story-ranks.json").read_text())
    sys.path[:0]=[str(data),str(next(INPUT.rglob("split_by_ids.py")).parent)]
    import score,submission
    from split_by_ids import reader_folds

    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    q=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    groups=read(data/"train_groups.csv").group.loc[train.index]
    origin=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    base={k:dict(answer=r.answer,evidence=list(map(int,r.evidence.split()))) for k,r in origin.iterrows()}
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    times={p:str(d)[:10] for p,d in posts.date.items()}
    gold={g["id"]:g for g in score.load_gold([str(data/"train.csv")])}
    old={k:score.score_item(g,base[k]) for k,g in gold.items()}
    packets={}
    if use_window or use_descriptor:
        tag="descriptor-bridge" if use_descriptor else "local-window-retrieval"
        rank_file=next(p for p in INPUT.rglob("ranks.json") if p.parent.name==tag)
        rank_data=rank_file.read_bytes()
        retrieval_sha=sha256(rank_data).hexdigest()
        assert retrieval_sha==json.loads(rank_file.with_name("metrics.json").read_bytes())["ranks_sha256"]
        rank_lists=json.loads(rank_data)
        assert set(rank_lists)==set(q.index)
    if global_search:
        vectors_path=next(INPUT.rglob("portable-evaluation.json")).parent/"reference/2b/e5-vectors.npy"
        vectors=np.load(vectors_path,mmap_mode="r")
        assert len(vectors)==len(q)+len(posts)
        columns=typed_index(posts)
        published=pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
        print("NTO_TYPED_UNITS_INDEX",{k:len(v) for k,v in columns.items()},flush=True)
    for index,row in enumerate(q.itertuples()):
        k=row.Index
        mode,(_,unit,_)=request(row.question.lower(),row.unit.lower())
        if row.answer_format!="number" or not (unit is not None if typed_search else mode):
            continue
        joined=[p for pair in zip(old_ranks[k]["expansion"],learned[k]["adapted"]) for p in pair]
        ids=list(dict.fromkeys([*base[k]["evidence"],*joined]))[:19]
        if use_descriptor:
            order=rank_lists[k]
            if not order["eligible"]:
                continue
            start,end=order["target_range"]
            query=row._replace(question=row.question[start:end])
            packets[k]={"full_control":collect(row,order["background"],posts,times,True,True)}
            for name,ranking in (("local_control","background"),("target_search","target"),("bridge_search","bridge")):
                docs=order[ranking]
                assert len(docs)==48
                packets[k][name]=collect(query,docs,posts,times,True,True)
            if price_roles:
                for name,ranking in (("bounded_control","background"),("bounded_target","target")):
                    packets[k][name]=collect(query,order[ranking],posts,times,True,True,bounded_change=True)
                for name,ranking in (("price_control","background"),("price_bridge","bridge"),("price_target","target")):
                    packets[k][name]=collect(query,order[ranking],posts,times,True,True,price_roles=True)
        elif use_window:
            order=rank_lists[k]
            head=list(dict.fromkeys([*base[k]["evidence"][:3],*order["background"]]))[:32]
            packets[k]={}
            for name,ranking in (("window_control","background"),("whole_tail","whole"),("window_tail","window")):
                docs=list(dict.fromkeys([*head,*order[ranking],*order["background"]]))[:48]
                assert len(docs)==48
                packets[k][name]=collect(row,docs,posts,times,True,True)
                if check_boundaries and name=="window_control":
                    packets[k]["bounded_control"]=collect(row,docs,posts,times,True,True,bounded_change=True)
        elif global_search:
            wider=targeted(row,ids,posts,published,vectors[:len(q)],vectors[len(q):],columns,index)
            packets[k]={"local":collect(row,ids,posts,times,True,True),
                        "typed":collect(row,wider,posts,times,True,True)}
        else:
            packets[k]={"literal":collect(row,ids,posts,times,False),"shared":collect(row,ids,posts,times,True)}
    print("NTO_SHARED_UNITS_READY",len(packets),flush=True)

    thresholds=[(gap,floor) for gap in (.025,.06,.12,.20) for floor in (.33,.45,.58,.72)]
    folds=reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
    modes=("local","typed") if global_search else ("literal","shared")
    if use_window:
        modes=("window_control","whole_tail","window_tail")
    if use_descriptor:
        modes=("full_control","local_control","target_search","bridge_search")
    if price_roles:
        modes=(*modes,"bounded_control","bounded_target","price_control","price_bridge","price_target")
    if check_boundaries:
        modes=(*modes,"bounded_control")
    expanded=modes[-1]
    arms={method:origin.copy() for method in (*modes,"guarded")}
    gates=[]
    for fit,held in folds:
        keys=train.index[fit].intersection(packets)
        details=[]
        for _,valid in GroupKFold(3).split(keys,groups=groups.loc[keys]):
            gains=Counter()
            for k in keys[valid]:
                for limits in thresholds:
                    pred=predict(k,packets,base,expanded,*limits)
                    if pred:
                        gains[limits]+=gold[k]["_w"]*(score.score_item(gold[k],pred)["s"]-old[k]["s"])
            details.append(gains)
        safe=[gate for gate in thresholds if min(x[gate] for x in details)>=0 and sum(x[gate]>0 for x in details)>=2]
        gate=max(safe,key=lambda a:sum(x[a] for x in details)) if safe else None
        gates.append(gate)
        for k in q.index[held].intersection(packets):
            for method,output in arms.items():
                candidate=(predict(k,packets,base,expanded,*gate) if gate else None) if method=="guarded" else predict(k,packets,base,method)
                if candidate:
                    output.loc[k]=candidate["answer"]," ".join(map(str,candidate["evidence"]))

    coverage=defaultdict(Counter)
    for k in train.index.intersection(packets):
        item=gold[k]
        truth,_=score.norm(item["answer"],"number")
        for mode,options in packets[k].items():
            good=[p for a,_,p,_ in options if score.correct(float(a),truth,"number")]
            for tag in ("all",item["level"]):
                stats=coverage[tag,mode]
                stats["questions"]+=1
                stats["any"]+=bool(options)
                stats["correct"]+=bool(good)
                stats["correct_cited"]+=any(p in item["_G"] for p in good)
    report={"baseline":score.total(old.values()),"coverage":dict(("/".join(k),v) for k,v in coverage.items()),"gates":gates,"arms":{}}
    if use_window or use_descriptor:
        report["descriptor_sha256" if use_descriptor else "window_sha256"]=retrieval_sha
    for name,pred in arms.items():
        files={}
        for part,subset in (("train",train),("test",test)):
            path=OUT/f"{name}-{part}.csv"
            out=pred.loc[subset.index]
            out.to_csv(path)
            assert all(times[int(p)]<=subset.at[k,"asked_at"] for k,r in out.iterrows() for p in r.evidence.split())
            assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            if part=="test":
                assert out.index.equals(read(data/"sample_submission.csv").index)
            files[part]=dict(changes=int(out.ne(origin.loc[subset.index]).any(axis=1).sum()),sha256=sha256(path.read_bytes()).hexdigest())
        results=[score.score_item(item,dict(answer=pred.at[k,"answer"],evidence=pred.at[k,"evidence"].split()))
                 for k,item in gold.items()]
        report["arms"][name]=dict(S=score.total(results),files=files)
    payload=json.dumps(packets,sort_keys=True).encode()
    (OUT/"candidates.json").write_bytes(payload)
    report["candidates_sha256"]=sha256(payload).hexdigest()
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_SHARED_UNITS_RESULT",report["coverage"],{k:m["S"] for k,m in report["arms"].items()},flush=True)


if __name__=="__main__":
    run()

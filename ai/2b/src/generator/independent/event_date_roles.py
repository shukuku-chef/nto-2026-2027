"""Read dates as publication, planned, completed, or superseded event dates."""
from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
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
OUT=Path("/kaggle/working")/"event-date-roles-prospective"
SEED=6221
PLANNED=re.compile(r"планир|намеч|ожида|должн|обещ|назнач|состоится|откроет|пройдет|заплан|"
                   r"начнет|завершит|запустят|обновят|стартует|появится|\bбудет\b|\bбудут\b")
REALIZED=re.compile(r"состоял|прош[её]л|открыли|запусти|заверш|заработал|ввели|обновил|появил")
CHANGE=re.compile(r"перенес|отлож|отмен|сдвин|не состоится|переигра")
REPORT=re.compile(r"публикац|опубликов|сообщ|рассказ|написа|объяв")
EARLIEST=re.compile(r"впервые|перв[оыаяеую]+\s+(?:раз|публикац|сообщ|упомин)")
LATEST=re.compile(r"последн[еияю]+\s+(?:раз|публикац|сообщ|упомин)")
ESTIMATE=re.compile(r"план|намеч|ожида|должн|обещ|назнач|анонс|состоится|откроется|перенес")
PAST_QUESTION=re.compile(r"состоял|прош[лёе]|открыли|запустили|завершили|было|ввели|обновили")
SENTENCES=re.compile(r"(?<=[.!?])\s+|\n+")
ISO=re.compile(r"(?<!\d)20\d\d-[01]\d-[0-3]\d(?!\d)")
SHORT_DATE_LINE=re.compile(r"^\s*(?:дата|начало|срок|старт|с\s+|до\s+|в\s+|\d)",re.I)
ASK_DEADLINE=re.compile(r"до как(?:ого\s+(?:числа|дня)|ой\s+дат\w*)|крайн\w+\s+срок|не позднее")
DEADLINE_PREFIX=re.compile(r"\b(?:до|не позднее)\s*$")


def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def unique(ids):
    return list(dict.fromkeys(ids))


def words(query,stems):
    short=re.sub(r"\bкогда\b|какого числа|на какой день|в какую дату|дата вопроса"," ",query)
    return stems(short)


def clue(test,txt,position):
    nearest=min((abs(m.start()-position) for m in test.finditer(txt)),default=250)
    return max(0.,1-nearest/105)


def collect_date_hits(row,ids,posts,times,helpers,with_roles,plan_context=False,explicit_deadline=False):
    stems,parse_dates,calendar=helpers
    query=row.question.lower().replace("ё","е")
    anchors=words(query,stems)
    cutoff=date.fromisoformat(row.asked_at)
    ask_plan=bool(ESTIMATE.search(query))
    want_future=ask_plan or not PAST_QUESTION.search(query)
    ask_report=bool(REPORT.search(query)) and not re.search(r"на как[уюой]\s+(?:дату|день)|когда.*состо|на какое число",query)
    ask_early=bool(EARLIEST.search(query))
    ask_late=bool(LATEST.search(query))
    ask_deadline=explicit_deadline and bool(ASK_DEADLINE.search(query))
    by_day=defaultdict(list)
    for pos,pid in enumerate(ids):
        published=times[pid]
        assert published<=cutoff
        text=posts.at[pid,"text"].lower().replace("ё","е").translate(str.maketrans({"\xa0":" ","\u202f":" ","\u2009":" "}))
        snippets=[s for s in SENTENCES.split(text) if s.strip()]
        doc_terms=stems(text)
        doc_match=len(doc_terms&anchors)/max(1,len(anchors))
        if not snippets:
            snippets=[text]
        best=max(snippets,key=lambda s:len(anchors&stems(s)))
        extracts=[(published,0,0,best,.0,False)]
        for line_number,line in enumerate(snippets[:55]):
            mentions=[(d,r,k) for d,r,k in parse_dates(line,published) if k in (1,2,3)]
            for m in ISO.finditer(line):
                try:
                    day=date.fromisoformat(m[0])
                except ValueError:
                    continue
                mentions.append((day,m.start(),1))
            mentions=unique(mentions)
            shift=with_roles and bool(CHANGE.search(line)) and len({d for d,_,_ in mentions})>=2
            last=max((x for _,x,_ in mentions),default=0)
            adjacent=False
            if plan_context and mentions and not CHANGE.search(line):
                before=snippets[line_number-1] if line_number else ""
                if PLANNED.search(before) and not CHANGE.search(before) and len(before)<=270:
                    parent=stems(before)&anchors
                    child=stems(line)&anchors
                    adjacent=bool(parent and (parent&child or (len(line)<=100 and SHORT_DATE_LINE.search(line))))
            for value,where,kind in mentions:
                # The last date of an explicit postponement is the replacement date.
                change=(1. if where==last else -1.) if shift else 0.
                extracts.append((value,where,kind,line,change,adjacent))
                candidate=next((m for m in calendar.finditer(line) if m.start()==where),None)
                if not with_roles or not candidate or candidate[3] or candidate[6] or kind!=1:
                    continue
                delta=(value-published).days
                if abs(delta)>180:
                    year=value.year+(1 if delta<0 else -1)
                    plausible=(delta<0 and (PLANNED.search(line) or adjacent)) or (delta>0 and REALIZED.search(line))
                    if plausible:
                        try:
                            extracts.append((value.replace(year=year),where,kind,line,change,adjacent))
                        except ValueError:
                            pass
        for day,where,kind,line,change,adjacent in extracts:
            future=(day-cutoff).days
            long_deadline=False
            if future>370 and ask_deadline and kind==1 and DEADLINE_PREFIX.search(line[max(0,where-30):where]):
                dated=calendar.match(line,where)
                long_deadline=bool(dated and (dated[3] or dated[6]) or ISO.match(line,where))
            if future>0 and (not with_roles or not want_future or ask_report
                             or (not PLANNED.search(line) and change<=0 and not adjacent)
                             or (future>370 and not long_deadline)):
                continue
            if abs((day-published).days)>800:
                continue
            near=line[max(0,where-115):where+125] if kind else line[:380]
            local_match=len(stems(near)&anchors)/max(1,len(anchors))
            plan=max(clue(PLANNED,line,where),.35*adjacent)
            done=clue(REALIZED,line,where)
            neg=clue(CHANGE,line,where)
            strength=.53*local_match+.23*doc_match+.14/(1+pos)+.10*(kind==0 if ask_report else kind!=0)
            if with_roles:
                strength+=.17*(plan if ask_plan or future>0 else done)+.12*change-.08*neg*(change<=0)
            fields=[strength,local_match,doc_match,1/(1+pos),kind==0,kind in (1,2),kind==3,
                    np.log1p(abs((day-published).days))/8,np.log1p(max(0,(cutoff-day).days))/8]
            role=[plan,done,neg,change,ask_plan,ask_report,ask_early,ask_late,future>0,
                  plan*ask_plan,done*(not ask_plan),kind==0 and ask_report]
            by_day[str(day)].append((pid,published,strength,fields,role,float(change),kind))
    labels=[]
    vectors=[]
    refs=[]
    for day,items in by_day.items():
        calendar_day=date.fromisoformat(day)
        best=max(items,key=lambda q:q[2])
        positive=[q for q in items if q[5]>0]
        negative=[q for q in items if q[5]<0]
        new=max((q[1] for q in positive),default=date.min)
        cancelled=max((q[1] for q in negative),default=date.min)
        latest=max(q[1] for q in items)
        corroborates=len({q[1] for q in items if q[2]>=max(.23,best[2]-.16)})
        score_by_source={}
        for q in items:
            score_by_source[q[0]]=max(score_by_source.get(q[0],-1.),q[2])
        citations=sorted(score_by_source,key=lambda p:(-score_by_source[p],p))[:5]
        # A dated report on the chosen event date can corroborate an earlier plan.
        phased=any(q[1]<calendar_day and q[4][0]>.24 for q in items) and any(
               q[1]>=calendar_day and q[4][1]>.22 for q in items)
        shared=[len(score_by_source),corroborates,np.log1p(len(items)),np.log1p((cutoff-latest).days)/8]
        vectors.append([*best[3],*shared,*best[4],max(q[4][0] for q in items),max(q[4][1] for q in items),
                        new>cancelled,cancelled>new,phased,len(positive),len(negative)])
        labels.append(day)
        refs.append(citations)
    x=np.asarray(vectors,dtype=np.float32).reshape(-1,32)
    return labels,x if with_roles else x[:,:13],refs


def fit_model(keys,packets,gold):
    features,y,weights=[],[],[]
    for k in keys:
        answers,x,_=packets[k]
        if not len(answers):
            continue
        target=gold[k]["answer"]
        hits=np.array([v==target for v in answers])
        features.append(x)
        y.extend(hits)
        weights.extend(np.where(hits,.6/max(1,hits.sum()),.4/max(1,(~hits).sum()))*np.sqrt(gold[k]["_w"]))
    return HistGradientBoostingClassifier(max_iter=86,max_leaf_nodes=12,min_samples_leaf=18,learning_rate=.07,
             l2_regularization=2.,random_state=SEED).fit(np.vstack(features),np.array(y),sample_weight=np.array(weights)*15)


def choose(model,packet,prev):
    values,feat,proof=packet
    if not values:
        return None
    strengths=model.predict_proba(feat)[:,1]
    order=np.argsort(-strengths,kind="stable")
    j=order[0]
    old=[s for a,s in zip(values,strengths) if a==prev["answer"]]
    gap=strengths[j]-(strengths[order[1]] if len(order)>1 else 0.)
    return dict(answer=values[j],evidence=unique([*proof[j],*prev["evidence"]])[:5]),float(gap),float(strengths[j]-(old[0] if old else 0.))


def date_lookup(row,initial,docs,scores,published,posts,times,helpers):
    cutoff=np.datetime64(row.asked_at,"D")
    allowed=np.flatnonzero(published<=cutoff)
    sample=allowed[np.argpartition(-scores[allowed],511)[:512]] if len(allowed)>512 else allowed
    best=sample[np.lexsort((sample,-scores[sample]))]
    graded=[]
    for pos in best:
        pid=int(docs[pos])
        _,fields,_=collect_date_hits(row,[pid],posts,times,helpers,True,plan_context=True)
        if not len(fields):
            grade=0.
        elif fields[0,18]:
            grade=float(fields[0,1])
        else:
            explicit=(fields[:,5]>0)|(fields[:,6]>0)
            grade=float(np.max(fields[explicit,1]+.28*fields[explicit,21])) if explicit.any() else 0.
        graded.append((float(scores[pos])+.11*grade,pid))
    alternate=[p for _,p in sorted(graded,key=lambda row:(-row[0],row[1]))]
    return unique([*initial[:8],*(int(docs[i]) for i in best)])[:20],unique([*initial[:8],*alternate])[:20]


def main(use_word_dates=False,use_wide_search=False,use_plan_context=False,use_lookup=False,use_window=False,
         use_deadline=False):
    out_dir=OUT.with_name("event-date-word-forms") if use_word_dates else OUT
    if use_wide_search:
        out_dir=OUT.with_name("event-date-wide-search")
    if use_plan_context:
        out_dir=OUT.with_name("event-date-plan-context")
    if use_lookup:
        out_dir=OUT.with_name("event-date-source-lookup")
    if use_window:
        out_dir=OUT.with_name("event-date-window-tail")
    if use_deadline:
        assert use_window
        out_dir=OUT.with_name("event-date-deadline")
    out_dir.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    retrieval=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    sig=json.loads(retrieval.with_name("metrics.json").read_text())["sha256"]
    assert sha256(retrieval.read_bytes()).hexdigest()==sig
    new=json.loads(retrieval.read_text())
    old=json.loads((story/"independent-story-ranks.json").read_text())
    wider={}
    if use_wide_search:
        rank_file=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="trained-background-merge")
        contents=rank_file.read_bytes()
        wide_sha=sha256(contents).hexdigest()
        assert wide_sha==json.loads(rank_file.with_name("metrics.json").read_bytes())["sha256"]["ranks"]
        wider=json.loads(contents)
        assert set(wider)==set(old)
    if use_window:
        rank_file=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="local-window-retrieval")
        window_raw=rank_file.read_bytes()
        window_sha=sha256(window_raw).hexdigest()
        assert window_sha==json.loads(rank_file.with_name("metrics.json").read_bytes())["ranks_sha256"]
        window_lists=json.loads(window_raw)
        assert set(window_lists)==set(old)
    for name in ("focus_grounding.py","quantities.py","split_by_ids.py"):
        sys.path.insert(0,str(next(INPUT.rglob(name)).parent))
    sys.path.insert(0,str(data))
    import score
    import submission
    from quantities import dates as parse_dates,calendar
    from focus_grounding import stems
    from split_by_ids import reader_folds
    if use_word_dates:
        from word_date_mentions import written_dates

        def custom_dates(text,published):
            yield from parse_dates(text,published)
            yield from written_dates(text,published)
    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    qs=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    groups=read(data/"train_groups.csv").group.loc[train.index]
    base=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    prev={k:dict(answer=r.answer,evidence=list(map(int,r.evidence.split()))) for k,r in base.iterrows()}
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    times={p:date.fromisoformat(str(d)) for p,d in posts.date.items()}
    gold={g["id"]:g for g in score.load_gold([str(data/"train.csv")])}
    assert set(qs.index)==set(old)==set(new)
    if use_lookup:
        vectors_path=next(INPUT.rglob("portable-evaluation.json")).parent/"reference/2b/e5-vectors.npy"
        raw_vectors=np.load(vectors_path,mmap_mode="r")
        assert len(raw_vectors)==len(qs)+len(posts) and posts.index.is_unique
        vectors=np.array(raw_vectors,dtype=np.float32,copy=True)
        vectors/=np.linalg.norm(vectors,axis=1,keepdims=True).clip(1e-8)
        docs=posts.index.to_numpy()
        published=pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
        lookup_scores={}
        indices=np.flatnonzero(qs.answer_format.eq("date").to_numpy())
        for i in range(0,len(indices),24):
            group=indices[i:i+24]
            matrix=(vectors[len(qs):]@vectors[group].T).T
            lookup_scores.update(zip(qs.index[group],matrix,strict=True))
    designs={"basic":(False,parse_dates),"roles":(True,parse_dates)}
    if use_word_dates:
        designs["words"]=(True,custom_dates)
    if use_wide_search:
        designs["wide_control"]=(True,parse_dates)
        designs["wide"]=(True,custom_dates if use_word_dates else parse_dates)
    if use_plan_context:
        designs["plan_context"]=(True,parse_dates)
    if use_lookup:
        designs.update(lookup_control=(True,parse_dates),lookup=(True,parse_dates))
    if use_window:
        designs.update({name:(True,parse_dates) for name in ("window_control","whole_tail","window_tail")})
    if use_deadline:
        designs.update({name:(True,parse_dates) for name in
                        ("deadline_control","deadline_window","adapted_control","deadline_adapted")})
    preferred=next(reversed(designs))
    packs={}
    wide_counts=[]
    for row in qs.itertuples():
        if row.answer_format!="date":
            continue
        k=row.Index
        raw=old[k]["raw"][:20]
        expanded=unique(p for pair in zip(old[k]["expansion"],new[k]["adapted"]) for p in pair)[:20]
        packs[k]={}
        searched={"wide_control":expanded,"wide":expanded}
        if use_wide_search:
            a,b,c=old[k]["expansion"],new[k]["adapted"],wider[k]["background"]
            searched["wide_control"]=unique([*expanded,*(p for pair in zip(a,b) for p in pair)])[:72]
            searched["wide"]=unique([*expanded,*(p for trio in zip(c,a,b) for p in trio)])[:72]
            budget=min(map(len,searched.values()))
            searched={name:docs[:budget] for name,docs in searched.items()}
            wide_counts.append(budget)
        if use_plan_context:
            searched["plan_context"]=searched["wide"] if use_wide_search else expanded
        if use_lookup:
            trial=date_lookup(row,expanded,docs,lookup_scores[k],published,posts,times,(stems,parse_dates,calendar))
            searched.update(zip(("lookup_control","lookup"),trial,strict=True))
        if use_window:
            order=window_lists[k]
            head=order["background"][:32]
            searched["window_control"]=order["background"]
            searched["whole_tail"]=unique([*head,*order["whole"],*order["background"]])[:48]
            searched["window_tail"]=unique([*head,*order["window"],*order["background"]])[:48]
            assert all(len(searched[name])==48 for name in ("window_control","whole_tail","window_tail"))
        if use_deadline:
            searched["deadline_control"]=searched["window_control"]
            searched["deadline_window"]=searched["window_tail"]
            searched["adapted_control"]=new[k]["adapted"][:48]
            searched["deadline_adapted"]=searched["adapted_control"]
        for suffix,ids in (("raw",raw),("expanded",expanded)):
            for label,(flag,parser) in designs.items():
                sites=searched.get(label,ids) if suffix=="expanded" else ids
                packs[k][label,suffix]=collect_date_hits(row,sites,posts,times,(stems,parser,calendar),flag,
                                                        plan_context=label=="plan_context",
                                                        explicit_deadline=label.startswith("deadline_"))
    original={k:score.score_item(g,prev[k]) for k,g in gold.items()}
    outputs={k:base.copy() for k in (*designs,"guarded")}
    candidate_keys={k:[a for a in v[preferred,"expanded"][0]] for k,v in packs.items()}
    (out_dir/"candidate-dates.json").write_text(json.dumps(candidate_keys,sort_keys=True))
    print("NTO_DATE_ROLES_READY",len(packs),flush=True)

    raw_models={label:{k:v[label,"raw"] for k,v in packs.items()} for label in designs}
    grid=((.08,.12),(.15,.23),(.22,.38),(.34,.55))
    gates=[]
    folds=reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(qs))))
    for fold,(fit,held) in enumerate(folds):
        ids=train.index[fit].intersection(list(packs))
        gains=[]
        for a,b in GroupKFold(2).split(ids,groups=groups.loc[ids]):
            model=fit_model(ids[a],raw_models[preferred],gold)
            values=Counter()
            for k in ids[b]:
                guess=choose(model,raw_models[preferred][k],prev[k])
                if guess is None:
                    continue
                row,gap,diff=guess
                delta=(score.score_item(gold[k],row)["s"]-original[k]["s"])*gold[k]["_w"]
                for t in grid:
                    if gap>=t[0] and diff>=t[1]:
                        values[t]+=delta
            gains.append(values)
        possible=[t for t in grid if min(x[t] for x in gains)>0]
        gate=max(possible,key=lambda t:sum(x[t] for x in gains)) if possible else None
        gates.append(gate)
        for name in designs:
            model=fit_model(ids,raw_models[name],gold)
            for k in qs.index[held].intersection(list(packs)):
                guess=choose(model,packs[k][name,"expanded"],prev[k])
                if guess is None:
                    continue
                row,gap,diff=guess
                entry=row["answer"]," ".join(map(str,row["evidence"]))
                outputs[name].loc[k]=entry
                if name==preferred and gate and gap>=gate[0] and diff>=gate[1]:
                    outputs["guarded"].loc[k]=entry
        print("NTO_DATE_ROLES_FOLD",fold,gate,flush=True)

    subset=[k for k in train.index if k in packs]
    future=[k for k in subset if gold[k]["answer"]>train.at[k,"asked_at"] and gold[k]["answer"] not in score.SPECIAL]
    stats=dict(retrieval_sha256=sig,settings=gates,baseline=score.total(list(original.values())),
               date_baseline=score.total([original[k] for k in subset]),
               future_baseline=score.total([original[k] for k in future]),variants={},coverage={})
    if use_wide_search or use_lookup or use_window:
        if use_wide_search:
            stats["wide_sha256"]=wide_sha
            stats["wide_average_documents"]=float(np.mean(wide_counts))
            stats["wide_added_correct"]=sum(gold[k]["answer"] in packs[k]["wide","expanded"][0]
                                            and gold[k]["answer"] not in packs[k]["wide_control","expanded"][0] for k in subset)
        if use_window:
            stats["window_sha256"]=window_sha
            stats["new_window_answers"]={name:sum(gold[k]["answer"] in packs[k][name,"expanded"][0]
                and gold[k]["answer"] not in packs[k]["window_control","expanded"][0] for k in subset)
                for name in ("whole_tail","window_tail")}
        if use_deadline:
            stats["new_deadline_answers"]={name:sum(gold[k]["answer"] in packs[k][name,"expanded"][0]
                and gold[k]["answer"] not in packs[k][control,"expanded"][0] for k in subset)
                for name,control in (("deadline_control","window_control"),("deadline_window","window_tail"),
                                     ("deadline_adapted","adapted_control"))}
        packet={k:{"expanded":[(day,float(x[0]),refs) for day,x,refs in zip(*v[preferred,"expanded"],strict=True)]}
                for k,v in packs.items()}
        content=json.dumps(packet,sort_keys=True).encode()
        (out_dir/"candidates.json").write_bytes(content)
        stats["candidates_sha256"]=sha256(content).hexdigest()
    if use_word_dates:
        stats["word_expansion"]=dict(changed=sum(set(v["words","expanded"][0])!=set(v["roles","expanded"][0]) for v in packs.values()),
            added_correct=sum(gold[k]["answer"] in packs[k]["words","expanded"][0]
                              and gold[k]["answer"] not in packs[k]["roles","expanded"][0] for k in subset))
        lookup=defaultdict(Counter)
        for k in subset:
            answer=gold[k]["answer"]
            if answer in score.SPECIAL or answer in packs[k]["roles","expanded"][0]:
                continue
            target=date.fromisoformat(answer)
            refs=gold[k]["_G"]
            evidence_text=[(p,posts.at[p,"text"].lower().replace("ё","е")) for p in refs]
            literal=any(answer in text or any(d==target and kind!=0 for d,_,kind in parse_dates(text,times[p]))
                        for p,text in evidence_text)
            words_only=any(d==target for p,text in evidence_text for d,_,_ in written_dates(text,times[p]))
            features={"questions":True,"explicit_control":literal,"explicit_words":words_only,
                      "publication_day":any(times[p]==target for p in refs),"no_gold_sources":not refs}
            for scope in ("all",gold[k]["level"]):
                lookup[scope].update({name:int(hit) for name,hit in features.items()})
        stats["missing_control_audit"]=lookup
    if use_plan_context:
        comparison="wide" if use_wide_search else "roles"
        stats["plan_context"]=dict(changed=sum(set(v["plan_context","expanded"][0])!=set(v[comparison,"expanded"][0])
                                               for v in packs.values()),
            added_correct=sum(gold[k]["answer"] in packs[k]["plan_context","expanded"][0]
                              and gold[k]["answer"] not in packs[k][comparison,"expanded"][0] for k in subset))
    for name in designs:
        hit=sum(gold[k]["answer"] in packs[k][name,"expanded"][0] for k in subset)
        stats["coverage"][name]=dict(n=len(subset),hit=hit,future=len(future),
             future_hit=sum(gold[k]["answer"] in packs[k][name,"expanded"][0] for k in future))
    for name,frame in outputs.items():
        rows=[score.score_item(gold[k],dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split())) for k in train.index]
        info=dict(S=score.total(rows),date_S=score.total([v for v in rows if v["qid"] in packs]),
                  future_S=score.total([v for v in rows if v["qid"] in future]),files={})
        for part,questions in (("train",train),("test",test)):
            saved=frame.loc[questions.index]
            p=out_dir/f"{name}-{part}.csv"
            saved.to_csv(p)
            assert all(times[int(pid)]<=date.fromisoformat(questions.at[k,"asked_at"]) for k,r in saved.iterrows() for pid in r.evidence.split())
            assert not submission.validate_rows(submission.read_csv(p,["qid","answer","evidence"],exact=True),
                         submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            if part=="test":
                assert saved.index.equals(read(data/"sample_submission.csv").index)
            info["files"][part]=dict(changes=int(saved.ne(base.loc[questions.index]).any(axis=1).sum()),sha256=sha256(p.read_bytes()).hexdigest())
        stats["variants"][name]=info
    stats["candidate_sha256"]=sha256((out_dir/"candidate-dates.json").read_bytes()).hexdigest()
    (out_dir/"metrics.json").write_text(json.dumps(stats,indent=2))
    print("NTO_DATE_ROLES_RESULT",stats["coverage"],{a:v["S"] for a,v in stats["variants"].items()},flush=True)


if __name__=="__main__":
    with threadpool_limits(3):
        main()

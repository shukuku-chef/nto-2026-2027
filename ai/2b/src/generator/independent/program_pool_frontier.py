"""Audit the score ceiling after adding bounded symbolic answer proposals."""
from collections import defaultdict
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


INPUT=Path("/kaggle/input")
OUT=Path("/kaggle/working")/"program-pool-frontier"
LIMITS=(0,1,3,6,12,24)
BANK_DIGESTS={
    "numeric-choice-candidates":"3b16cee4831cb3f0f2d375bcb8daa5bcdbb92998d733baa2f63150d0e67cf2c6",
    "numeric-choice-event-candidates":"6c0c98dddff74047882d1822f2ba691cb0b84752e4b3238f59f9fe66404be4ec",
}


def load(path):
    return json.loads(path.read_text())


def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def numeric_bank(manifest,name):
    path=manifest.with_name(name+".json")
    raw=path.read_bytes()
    assert sha256(raw).hexdigest()==BANK_DIGESTS[name]
    return json.loads(raw)


def pack(answer,ids=()):
    return dict(answer=str(answer),evidence=list(dict.fromkeys(int(p) for p in ids)))


def numeric_candidates(data):
    for r in data:
        yield pack(r["answer"],[*(r.get("pair") or []),*r.get("evidence",[])])


def bridge_candidates(data):
    for mode in ("bridge","expanded","previous"):
        for value,docs in data.get(mode,[]):
            yield pack(value,docs)


def qa_candidates(inputs,key):
    for data in inputs.values():
        for mode in ("expanded","raw"):
            for value,_,docs in data.get(key,{}).get(mode,[]):
                yield pack(value,docs)


def score_shapes(pools):
    combined={}
    for pool in pools:
        seen=set()
        for rank,c in enumerate(pool):
            value=c["answer"]
            if value not in combined:
                combined[value]=[0.,[]]
            if value not in seen:
                combined[value][0]+=1/(6+rank)
                seen.add(value)
            combined[value][1].extend(c["evidence"])
    return [pack(v,docs) for v,(strength,docs) in sorted(combined.items(),key=lambda x:-x[1][0])]


def late_proposals():
    specs=(
        ("geographic_status","status","status-geographic-context","geographic_joined_bridge"),
        ("asserted_outcomes","status","status-asserted-outcomes","outcome_retrieved"),
        ("event_mean","number","mean-event-scope","guarded"),
        ("adapted_event_mean","number","mean-activity","adapted"),
    )
    banks={}
    for name,fmt,folder,mode in specs:
        path=next((p for p in INPUT.rglob("candidates.json") if p.parent.name==folder),None)
        if not path:
            continue
        meta=load(path.with_name("metrics.json"))
        raw=path.read_bytes()
        check=meta["hashes"]["candidates"] if fmt=="number" else meta["candidates_sha256"]
        assert sha256(raw).hexdigest()==check
        rows=json.loads(raw)
        if name=="adapted_event_mean":
            prior=banks.get("event_mean",(fmt,{}))[1]
            proposals={qid:[pack(a,[p]) for a,_,p,*_ in row[mode]["guarded"]
                            if pack(a,[p]) not in prior.get(qid,[])]
                       for qid,row in rows.items() if row[mode]["guarded"]}
        elif fmt=="number":
            proposals={qid:[pack(a,[p]) for a,_,p in row[mode]] for qid,row in rows.items() if row[mode]}
        else:
            proposals={qid:[pack(a,refs[:1]) for _,a,refs in row[mode]] for qid,row in rows.items() if row[mode]}
        banks[name]=(fmt,proposals)
    road=next(INPUT.rglob("road-access-bank.json"),None)
    if road:
        raw=road.read_bytes()
        assert sha256(raw).hexdigest()=="058fc2da02e728f75fa83e6036ed313a9816669a95a3cbbb29113bfb13ceab96"
        banks["road_access"]=("date",{
            qid:[pack(r["answer"],r["evidence"]) for r in variants if "only_plan" in r["kind"]]
            for qid,variants in json.loads(raw).items()
        })
    concert=next((p for p in INPUT.rglob("candidates.json") if p.parent.name=="date-ticket-adjacent"),None)
    if concert:
        raw=concert.read_bytes()
        assert sha256(raw).hexdigest()=="3df647b140c01c59fbf721b56ffa033ad74139ee344ec10f410f89589beb9db9"
        banks["concert_dates"]=("date",{
            qid:[pack(row["answer"],row["evidence"])] for qid,row in json.loads(raw).items()
        })
    fare=next((p for p in INPUT.rglob("decisions.json") if p.parent.name=="transit-fare"),None)
    if fare:
        raw=fare.read_bytes()
        assert sha256(raw).hexdigest()=="23cf35dbd88de11ac821ddd062bfc2bdbbb133903b4aca2ce3c40ff0e6903fd1"
        banks["family_fare"]=("number",{
            qid:[pack(a,[p]) for a,p in row["kept"]] for qid,row in json.loads(raw).items() if row["accepted"]
        })
    statement=next((p for p in INPUT.rglob("candidates.json") if p.parent.name=="scoped-statement-math"),None)
    if statement:
        raw=statement.read_bytes()
        assert sha256(raw).hexdigest()==load(statement.with_name("metrics.json"))["candidates_sha256"]
        banks["statement_math"]=("number",{
            qid:[pack(a,[p]) for a,p,_ in row["options"]["agreed"]] for qid,row in json.loads(raw).items()
        })
    tender=next((p for p in INPUT.rglob("predictions.json") if p.parent.name=="repeat-tender"),None)
    if tender:
        raw=tender.read_bytes()
        assert sha256(raw).hexdigest()==load(tender.with_name("metrics.json"))["hash"]
        banks["repeated_tender"]=("number",{
            qid:[pack(a,[p,q]) for _,a,p,q in row["ranked"]] for qid,row in json.loads(raw).items()
        })
    closure=next(INPUT.rglob("closure-bank.json"),None)
    if closure:
        raw=closure.read_bytes()
        assert sha256(raw).hexdigest()=="795bd9f642bfa70293ba344e3d448f693c1b4bb4358b32be879ccf04a786cb08"
        banks["repeated_closure"]=("number",{
            qid:[pack(row["answer"],row["evidence"]) for row in variants]
            for qid,variants in json.loads(raw).items()
        })
    announced=next((p for p in INPUT.rglob("candidates.json") if p.parent.name=="calendar-clock-announced-months"),None)
    if announced:
        raw=announced.read_bytes()
        assert sha256(raw).hexdigest()==load(announced.with_name("metrics.json"))["candidate_sha256"]
        banks["announced_months"]=("number",{
            qid:[pack(a,refs) for a,_,refs in row["announced_months"]] for qid,row in json.loads(raw).items()
        })
    seasonal=next((p for p in INPUT.rglob("candidates.json") if p.parent.name=="calendar-clock-seasonal-publications"),None)
    if seasonal:
        raw=seasonal.read_bytes()
        assert sha256(raw).hexdigest()==load(seasonal.with_name("metrics.json"))["candidate_sha256"]
        banks["seasonal_publications"]=("number",{
            qid:[pack(a,refs) for a,_,refs in row["seasonal_publications"]] for qid,row in json.loads(raw).items()
        })
    premise=next((p for p in INPUT.rglob("candidates.json") if p.parent.name=="choice-premise-and-schedule"),None)
    if premise:
        raw=premise.read_bytes()
        assert sha256(raw).hexdigest()==load(premise.with_name("metrics.json"))["candidates_sha256"]
        banks["choice_premise_schedule"]=("choice",{
            qid:[pack(*row["options"]["agreed"])] for qid,row in json.loads(raw).items() if row["options"]["agreed"]
        })
    year=next((p for p in INPUT.rglob("candidates.json") if p.parent.name=="choice-premise-retrieval"),None)
    if year:
        raw=year.read_bytes()
        assert sha256(raw).hexdigest()==load(year.with_name("metrics.json"))["candidates_sha256"]
        banks["choice_launch_year"]=("choice",{
            qid:[pack(*row["options"]["year_tail"])] for qid,row in json.loads(raw).items()
            if row["kind"]=="year" and row["options"]["year_tail"]
        })
    inverse=next((p for p in INPUT.rglob("candidates.json") if p.parent.name=="inverse-match-score"),None)
    if inverse:
        raw=inverse.read_bytes()
        assert sha256(raw).hexdigest()==load(inverse.with_name("metrics.json"))["hashes"]["candidates"]
        banks["inverse_match_score"]=("choice",{
            qid:[pack(v[0],[v[2]]) for v in row["inverse"]] for qid,row in json.loads(raw).items()
        })
    minutes=next((p for p in INPUT.rglob("candidates.json") if p.parent.name=="anniversary-minutes-today"),None)
    if minutes:
        raw=minutes.read_bytes()
        assert sha256(raw).hexdigest()=="8da40e487e51266357b9f40a5945d25bc7d232a6133cb1680e25a005eccc1ea0"
        banks["anniversary_minutes"]=("number",{
            qid:[pack(r["answer"],r["evidence"]) for r in variants if set(r["clocks"])=={"meeting_relative"}]
            for qid,variants in json.loads(raw).items()
        })
    return banks


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    factorized=next(INPUT.rglob("factorized-input.json")).parent/"alternatives"
    prev=next(p for p in INPUT.rglob("item-frontier.json") if p.parent.name=="answer-frontier-audit")
    previous=load(prev.with_name("metrics.json"))
    assert sha256(prev.read_bytes()).hexdigest()==previous["case_sha256"]
    prior_items=load(prev)
    retrieval=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    ranks=load(retrieval)
    prior_ranks=load(story/"independent-story-ranks.json")
    packet=next(p for p in INPUT.rglob("candidates.json") if p.parent.name=="reciprocal-calendar")
    calendar=load(packet)
    assert sha256(packet.read_bytes()).hexdigest()==load(packet.with_name("metrics.json"))["sha256"]["candidates"]
    days=load(next(p for p in INPUT.rglob("candidate-dates.json") if p.parent.name=="event-date-roles-prospective"))
    banks=next(INPUT.rglob("program-bank-input.json"))
    news=numeric_bank(banks,"numeric-choice-candidates")
    events=numeric_bank(banks,"numeric-choice-event-candidates")
    extractive={}
    for name in ("extractive-operands","extractive-prospective-dates",
                 "extractive-comparison-roles","extractive-comparison-body"):
        path=next((p for p in INPUT.rglob("candidates.json") if p.parent.name==name),None)
        if path:
            assert sha256(path.read_bytes()).hexdigest()==load(path.with_name("metrics.json"))["candidates_sha256"]
            extractive[name]=load(path)
    window_path=next((p for p in INPUT.rglob("candidates.json") if p.parent.name=="calendar-clock-window-tail"),None)
    clocks_path=window_path or next((p for p in INPUT.rglob("candidates.json") if p.parent.name=="calendar-clock-audit"),None)
    clocks=None
    window_clocks={}
    if clocks_path:
        assert sha256(clocks_path.read_bytes()).hexdigest()==load(clocks_path.with_name("metrics.json"))["candidate_sha256"]
        clocks=load(clocks_path)
        if window_path:
            window_clocks={q:[pack(a,refs) for a,_,refs in row["window_control"]] for q,row in clocks.items()}
            for row in clocks.values():
                for mode in ("window_control","whole_tail","window_tail"):
                    row.pop(mode)
    categorical={}
    status_path=next((p for p in INPUT.rglob("candidates.json") if p.parent.name=="status-update-adjacent"),None)
    if status_path:
        assert sha256(status_path.read_bytes()).hexdigest()==load(status_path.with_name("metrics.json"))["candidates_sha256"]
        statuses=load(status_path)
        categorical["status"]={q:[pack(a,refs) for mode in ("adjacent_pair","adjacent")
                                  for _,a,refs in row[mode]] for q,row in statuses.items()}
    for folder in ("extractive-choice-spans","extractive-choice-relaxed","extractive-status-spans"):
        path=next((p for p in INPUT.rglob("candidates.json") if p.parent.name==folder),None)
        if path:
            assert sha256(path.read_bytes()).hexdigest()==load(path.with_name("metrics.json"))["candidates_sha256"]
            fmt="status" if folder=="extractive-status-spans" else "choice"
            items=categorical.setdefault(fmt,{})
            for q,row in load(path).items():
                options=items.setdefault(q,[])
                options.extend(pack(a,refs) for mode in ("expanded","raw") for a,_,refs in row[mode])
    background={}
    expanded_banks=("extractive-background","event-date-wide-search","event-date-plan-context","event-date-source-lookup")
    direct_banks=("calendar-background","calendar-trained-background","calendar-pair-context-teacher",
                  "calendar-prospective-intervals")
    for folder in (*expanded_banks,*direct_banks):
        path=next((p for p in INPUT.rglob("candidates.json") if p.parent.name==folder),None)
        if not path:
            continue
        meta=load(path.with_name("metrics.json"))
        check=meta.get("candidates_sha256") or meta["candidate_sha256"]
        assert sha256(path.read_bytes()).hexdigest()==check
        bank=load(path)
        for q,row in bank.items():
            alternatives=row.get("expanded",[]) if folder in expanded_banks else row
            background.setdefault(q,[]).extend(pack(a,refs) for a,_,refs in alternatives)
    trained_date=next((p for p in INPUT.rglob("predictions.json") if p.parent.name=="date-span-training"),None)
    if trained_date:
        check=load(trained_date.with_name("metrics.json"))["predictions_sha256"]
        assert sha256(trained_date.read_bytes()).hexdigest()==check
        for q,row in load(trained_date).items():
            for record in row.values():
                candidate=record["prediction"]
                background.setdefault(q,[]).append(pack(candidate["answer"],candidate["evidence"]))
    comparison={}
    compared=next((p for p in INPUT.rglob("candidates.json") if p.parent.name=="choice-comparison-roles"),None)
    if compared:
        check=load(compared.with_name("metrics.json"))["candidates_sha256"]
        assert sha256(compared.read_bytes()).hexdigest()==check
        comparison={q:[pack(record["answer"],record["evidence"]) for record in rows]
                    for q,rows in load(compared).items()}
    deadlines={}
    deadline_path=next((p for p in INPUT.rglob("candidates.json") if p.parent.name=="event-date-deadline"),None)
    if deadline_path:
        check=load(deadline_path.with_name("metrics.json"))["candidates_sha256"]
        assert sha256(deadline_path.read_bytes()).hexdigest()==check
        deadlines={q:[pack(answer,refs) for answer,_,refs in row["expanded"]]
                   for q,row in load(deadline_path).items()}
    descriptor_numbers={}
    descriptor_path=next((p for p in INPUT.rglob("candidates.json") if p.parent.name=="quantity-descriptor-prices"),None)
    if descriptor_path:
        check=load(descriptor_path.with_name("metrics.json"))["candidates_sha256"]
        assert sha256(descriptor_path.read_bytes()).hexdigest()==check
        descriptor_numbers={q:[pack(answer,[pid]) for answer,_,pid,_ in row["bounded_target"]]
                            for q,row in load(descriptor_path).items()}
    ongoing_states={}
    state_path=next((p for p in INPUT.rglob("candidates.json") if p.parent.name=="asof-state-spans"),None)
    if state_path:
        check=load(state_path.with_name("metrics.json"))["candidates_sha256"]
        assert sha256(state_path.read_bytes()).hexdigest()==check
        ongoing_states={q:pack("yes",row["interval"][1]) for q,row in load(state_path).items() if row["interval"]}
    ticket_statuses={}
    ticket_path=next((p for p in INPUT.rglob("candidates.json") if p.parent.name=="status-dated-descriptors"),None)
    if ticket_path:
        check=load(ticket_path.with_name("metrics.json"))["candidates_sha256"]
        assert sha256(ticket_path.read_bytes()).hexdigest()==check
        ticket_statuses={qid:[pack(answer,refs[:1]) for _,answer,refs in row["ticket_in_season"]]
                         for qid,row in load(ticket_path).items() if row["ticket_in_season"]}
    late_banks=late_proposals()
    sys.path.insert(0,str(data))
    import score
    import submission
    train=read(data/"train.csv")
    base=read(story/"pool-followup-oof.csv")
    stored=[read(p) for p in sorted(factorized.glob("*-oof.csv"))]
    outputs=("calendar-pair-rank","calibrated-utility-by-format","contrastive-evidence","numeric-evidence-dependencies")
    for token in outputs:
        packed=sorted(p for p in INPUT.rglob("*-train.csv") if p.parent.name==token)
        assert packed,token
        stored.extend(read(p) for p in packed)
    assert set(train.index)==set(base.index)==set(prior_items)
    post_dates=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date"]).set_index("post_id").date.astype(str).to_dict()
    diagnostics={}
    by=defaultdict(lambda:np.zeros(6))
    for item in score.load_gold([str(data/"train.csv")]):
        q=item["id"]
        fmt=item["answer_format"]
        asked=item["asked_at"]
        target=set(item["_G"])
        archive=pack(base.at[q,"answer"],base.at[q,"evidence"].split())
        actual=[archive,*[pack(t.at[q,"answer"],t.at[q,"evidence"].split()) for t in stored if q in t.index]]
        grounded=prior_ranks[q]["expansion"][:48]+ranks[q]["adapted"][:48]+[p for r in actual for p in r["evidence"]]
        extra=[]
        if fmt=="number":
            extra=score_shapes([list(numeric_candidates(news.get(q,[]))),list(numeric_candidates(events.get(q,[]))),
                                 list(bridge_candidates(calendar.get(q,{})))])
        elif fmt=="date":
            # The rule-based date pool has no confidence ordering and is used only without a cap.
            extra=[pack(d) for d in days.get(q,[])]
        seen={r["answer"] for r in actual}
        extra=[r for r in extra if r["answer"] not in seen and submission.valid_answer(r["answer"],fmt)
               and all(post_dates[p]<=asked for p in r["evidence"])]
        seen.update(r["answer"] for r in extra)
        if extractive:
            extra_qa=[r for r in score_shapes([list(qa_candidates(extractive,q))]) if r["answer"] not in seen
                      and submission.valid_answer(r["answer"],fmt) and all(post_dates[p]<=asked for p in r["evidence"])]
            seen.update(r["answer"] for r in extra_qa)
        if clocks is not None:
            clock_rows=clocks.get(q,{})
            extra_clocks=[r for r in score_shapes([[pack(a,docs) for a,_,docs in rows]
                                                    for rows in clock_rows.values()])
                          if r["answer"] not in seen and submission.valid_answer(r["answer"],fmt)
                          and all(post_dates[p]<=asked for p in r["evidence"])]
            seen.update(r["answer"] for r in extra_clocks)
        if categorical:
            extra_labels=[r for r in score_shapes([categorical.get(fmt,{}).get(q,[])])
                          if r["answer"] not in seen and submission.valid_answer(r["answer"],fmt)
                          and all(post_dates[p]<=asked for p in r["evidence"])]

        def summarize(added):
            truth,_=score.norm(item["answer"],fmt)
            answers=list(dict.fromkeys(r["answer"] for r in [*actual,*added]))
            hit=any(valid and score.correct(value,truth,fmt) for value,valid in (score.norm(a,fmt) for a in answers))
            sources=list(dict.fromkeys([*grounded,*(p for r in added for p in r["evidence"])]))
            sources=[p for p in sources if post_dates[p]<=asked]
            oracle=[p for p in sources if p in target][:5]
            fixed=score.score_item(item,archive)["s"]
            ceiling=max([fixed,*[score.score_item(item,dict(answer=a,evidence=oracle))["s"] for a in answers]])
            support=score.score_item(item,dict(answer=item["answer"],evidence=oracle))["s"]
            return np.array([1.,ceiling,hit,bool(oracle) or not target,len(added),support])

        candidates={str(n):extra[:n] if fmt!="date" else [] for n in LIMITS}
        candidates["unlimited"]=extra
        if extractive:
            candidates["plus_extractive"]=[*extra,*extra_qa]
        if clocks is not None:
            candidates["plus_calendars"]=[*candidates.get("plus_extractive",extra),*extra_clocks]
        if categorical:
            existing=candidates.get("plus_calendars",candidates.get("plus_extractive",extra))
            candidates["plus_labels"]=[*existing,*extra_labels]
        existing=candidates.get("plus_labels",candidates.get("plus_calendars",candidates.get("plus_extractive",extra)))
        if background:
            new=[r for r in score_shapes([background.get(q,[])]) if submission.valid_answer(r["answer"],fmt)
                 and all(post_dates[p]<=asked for p in r["evidence"])]
            candidates["plus_background"]=[*existing,*new]
        prior_pool=candidates.get("plus_background",existing)
        if comparison:
            more=[r for r in comparison.get(q,[]) if submission.valid_answer(r["answer"],fmt)
                  and all(post_dates[p]<=asked for p in r["evidence"])]
            candidates["plus_comparative"]=[*prior_pool,*more]
        before_window_clock=candidates.get("plus_comparative",prior_pool)
        if window_clocks:
            new_clocks=[r for r in window_clocks.get(q,[]) if submission.valid_answer(r["answer"],fmt)
                        and all(post_dates[p]<=asked for p in r["evidence"])]
            candidates["plus_window_clocks"]=[*before_window_clock,*new_clocks]
        before_deadline=candidates.get("plus_window_clocks",before_window_clock)
        if deadlines:
            more=[r for r in deadlines.get(q,[]) if r["answer"] not in score.SPECIAL
                  and submission.valid_answer(r["answer"],"date")
                  and (date.fromisoformat(r["answer"])-date.fromisoformat(asked)).days>370
                  and all(post_dates[p]<=asked for p in r["evidence"])]
            candidates["plus_deadline"]=[*before_deadline,*more]
        before_descriptor=candidates.get("plus_deadline",before_deadline)
        if descriptor_numbers:
            more=[r for r in descriptor_numbers.get(q,[]) if submission.valid_answer(r["answer"],fmt)
                  and all(post_dates[p]<=asked for p in r["evidence"])]
            candidates["plus_descriptor_numbers"]=[*before_descriptor,*more]
        before_states=candidates.get("plus_descriptor_numbers",before_descriptor)
        if ongoing_states:
            response=ongoing_states.get(q)
            more=[response] if response and fmt=="yesno" and all(post_dates[p]<=asked for p in response["evidence"]) else []
            candidates["plus_state_spans"]=[*before_states,*more]
        before_tickets=candidates.get("plus_state_spans",before_states)
        if ticket_statuses:
            more=[r for r in ticket_statuses.get(q,[]) if fmt=="status"
                  and all(post_dates[p]<=asked for p in r["evidence"])]
            candidates["plus_ticket_status"]=[*before_tickets,*more]
        final=candidates.get("plus_ticket_status",before_tickets)
        late_missing={}
        for name,(expected,bank) in late_banks.items():
            late_missing[name]=not bool(summarize(final)[2])
            added=[r for r in bank.get(q,[]) if fmt==expected and submission.valid_answer(r["answer"],fmt)
                   and all(post_dates[p]<=asked for p in r["evidence"])]
            final=[*final,*added]
            candidates[f"plus_{name}"]=final
        for name,additions in candidates.items():
            v=summarize(additions)*item["_w"]
            for scope in ("all",fmt,item["level"],f"{item['level']}/{fmt}"):
                by[scope,name]+=v
        diagnostics[q]={"format":fmt,"level":item["level"],"n_new":len(final),
                        "was_missing":prior_items[q]["answer_missing"],"still_missing":not bool(summarize(final)[2])}
        if background:
            diagnostics[q]["before_background_missing"]=not bool(summarize(existing)[2])
        if comparison:
            diagnostics[q]["before_comparative_missing"]=not bool(summarize(prior_pool)[2])
        if window_clocks:
            diagnostics[q]["before_window_clock_missing"]=not bool(summarize(before_window_clock)[2])
        if deadlines:
            diagnostics[q]["before_deadline_missing"]=not bool(summarize(before_deadline)[2])
        if descriptor_numbers:
            diagnostics[q]["before_descriptor_missing"]=not bool(summarize(before_descriptor)[2])
        if ongoing_states:
            diagnostics[q]["before_states_missing"]=not bool(summarize(before_states)[2])
        if ticket_statuses:
            diagnostics[q]["before_tickets_missing"]=not bool(summarize(before_tickets)[2])
        if late_banks:
            diagnostics[q]["late_missing"]=late_missing

    result={"prior_item_sha256":previous["case_sha256"],"scope":{}}
    for (scope,name),(weight,ceiling,hit,source,count,known) in by.items():
        result["scope"].setdefault(scope,{})[name]=dict(joint=100*ceiling/weight,hit=100*hit/weight,
              citation_hit=100*source/weight,new_per_question=count/weight,known_answer=100*known/weight)
    original=result["scope"]["all"]["0"]["joint"]
    assert abs(original-previous["scopes"]["all"]["joint"])<1e-8,(original,previous["scopes"]["all"]["joint"])
    result["new_correct_items"]=sum(v["was_missing"] and not v["still_missing"] for v in diagnostics.values())
    if background:
        result["background_recovered_items"]=sum(
            v["before_background_missing"] and not v.get("before_comparative_missing",v["still_missing"])
            for v in diagnostics.values()
        )
    if comparison:
        result["comparative_recovered_items"]=sum(
            v["before_comparative_missing"] and not v.get("before_window_clock_missing",v["still_missing"])
            for v in diagnostics.values()
        )
    if window_clocks:
        result["window_clock_recovered_items"]=sum(
            v["before_window_clock_missing"] and not v.get("before_deadline_missing",v["still_missing"])
            for v in diagnostics.values()
        )
    if deadlines:
        result["deadline_recovered_items"]=sum(
            v["before_deadline_missing"] and not v.get("before_descriptor_missing",v["still_missing"])
            for v in diagnostics.values()
        )
    if descriptor_numbers:
        result["descriptor_recovered_items"]=sum(
            v["before_descriptor_missing"] and not v.get("before_states_missing",v["still_missing"])
            for v in diagnostics.values()
        )
    if ongoing_states:
        result["state_recovered_items"]=sum(
            v["before_states_missing"] and not v.get("before_tickets_missing",v["still_missing"])
            for v in diagnostics.values()
        )
    if ticket_statuses:
        first_late=next(iter(late_banks),None)
        result["ticket_recovered_items"]=sum(
            v["before_tickets_missing"] and not v.get("late_missing",{}).get(first_late,v["still_missing"])
            for v in diagnostics.values()
        )
    late_names=list(late_banks)
    for name,following in zip(late_names,[*late_names[1:],None]):
        result[f"{name}_recovered_items"]=sum(
            v["late_missing"][name] and not v["late_missing"].get(following,v["still_missing"])
            for v in diagnostics.values()
        )
    if extractive:
        result["extractive_sources"]=list(extractive)
    content=json.dumps(diagnostics,sort_keys=True).encode()
    result["diagnostic_sha256"]=sha256(content).hexdigest()
    (OUT/"diagnostics.json").write_bytes(content)
    (OUT/"metrics.json").write_text(json.dumps(result,indent=2))
    print("NTO_PROGRAM_FRONTIER",result["scope"]["all"],flush=True)


if __name__=="__main__":
    run()

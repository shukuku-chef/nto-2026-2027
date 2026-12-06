"""Build training-only supervision with explicit and reproducible numeric proofs."""

from collections import Counter, defaultdict
from datetime import date
from hashlib import sha256
import io
from itertools import permutations
import json
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import zipfile

import pandas as pd

from isolated_reader_vote import FILES, INPUT, read
from isolated_structured_reader import compact_excerpt, decide_with_pointers, execute, expected_operation, packed_excerpt, pointer_sources, prompt_for, quantities


OUT = Path("/kaggle/working/structured-supervision")


def target_for(row, candidates, gold_sources, score, dates):
    evidence = [i+1 for i,(p,_,_) in enumerate(candidates) if p in gold_sources][:5]
    answer,valid=score.norm(row.answer,row.answer_format)
    if not valid or answer=="skip":
        return None
    result=dict(answer=row.answer,citations=evidence,op="literal",operands=[])
    if answer=="no_info":
        result["citations"]=[]
        return result
    if not evidence:
        return None
    witnesses=[candidates[i-1] for i in evidence]
    possible={x for _,day,text in witnesses for x,_,kind in dates(text.lower(),day) if kind<=3}
    if row.answer_format=="date" and answer!="promised" and answer not in {x.isoformat() for x in possible}:
        return None
    if row.answer_format!="number" or not isinstance(answer,float):
        return result
    atoms={x for _,_,text in witnesses for x in quantities(text)}
    if any(score.correct(x,answer,"number") for x in atoms):
        return result

    alternatives=set()
    for left,right in permutations(sorted(atoms)[:24],2):
        for op in ("add","sub","ratio","increase"):
            operands=(left,right) if op not in ("add","sub") else tuple(sorted((left,right)))
            actual=execute(op,list(operands),atoms,possible,score,row.unit)
            if actual is not None and score.correct(actual,answer,"number"):
                alternatives.add((op,operands))
    for left,right in permutations(sorted(possible)[:20],2):
        if left>=right:
            continue
        operands=(left.isoformat(),right.isoformat())
        for op in ("days","weeks","months","years"):
            actual=execute(op,list(operands),atoms,possible,score,row.unit)
            if actual is not None and score.correct(actual,answer,"number"):
                alternatives.add((op,operands))
    if len(alternatives)!=1:
        return None
    result["op"],result["operands"]=next(iter(alternatives))
    return result


def proof_target(row,candidates,gold_sources,score,dates):
    answer,valid=score.norm(row.answer,row.answer_format)
    if not valid or answer=="skip":
        return None
    witnesses={i:(day,text) for i,(pid,day,text) in enumerate(candidates,1) if pid in gold_sources}
    if answer=="no_info":
        return dict(answer=row.answer,citations=[],op="literal",operands=[])
    if not witnesses:
        return None

    def label(proof=(),op="literal",operands=()):
        evidence=list(dict.fromkeys([*proof,*witnesses]))[:5]
        return dict(answer=row.answer,citations=evidence,op=op,operands=list(operands))

    if row.answer_format not in {"number","date"} or answer=="promised":
        return label()
    numbers,calendar=defaultdict(set),defaultdict(set)
    for pos,(day,text) in witnesses.items():
        for value in quantities(text):
            if math.isfinite(value):
                numbers[value].add(pos)
        for value,_,kind in dates(text.lower(),day):
            if kind<=3:
                calendar[value.isoformat()].add(pos)
    if row.answer_format=="date":
        return label(sorted(calendar[answer])) if answer in calendar else None
    if not isinstance(answer,float) or not math.isfinite(answer):
        return None

    intent=expected_operation(row.question)
    if intent is None:
        literals=[v for v in numbers if score.correct(v,answer,"number")]
        if literals:
            best=min(literals,key=lambda value:(abs(value-answer),min(numbers[value])))
            return label(sorted(numbers[best]))
    numeric_ops=("add","sub","ratio","increase")
    date_ops=("days","weeks","months","years")
    commutative={"add","sub",*date_ops}
    choices=[]
    all_dates={date.fromisoformat(value) for value in calendar}
    for index, ops in ((numbers,numeric_ops),(calendar,date_ops)):
        if intent=="interval":
            ops=date_ops if index is calendar else ()
        elif intent is not None:
            ops=(intent,) if intent in ops else ()
        if not ops:
            continue
        for left,right in permutations(sorted(index),2):
            for op in ops:
                if op in commutative and left>=right:
                    continue
                values=[left,right]
                found=execute(op,values,numbers,all_dates,score,row.unit,exact=True)
                if found is None or not score.correct(found,answer,"number"):
                    continue
                shared=index[left]&index[right]
                proof=[min(shared)] if shared else [min(index[left]),min(index[right])]
                choices.append(label(proof,op,values))
                if len(choices)>1:
                    return None
    return choices[0] if choices else None


def pointer_example(row, docs, target, score, dates, operand_pids=None):
    pointers = pointer_sources(docs, dates, row.unit)
    answer, valid = score.norm(target["answer"], "number")
    if not valid:
        return None
    labels = []
    if isinstance(answer, float):
        literal = target["op"] == "literal"
        wanted = [answer] if literal else target["operands"]
        priority = {position: rank for rank, position in enumerate(target["citations"])}
        for i,value in enumerate(wanted):
            matches = []
            for name, (position, observed) in pointers.items():
                if position not in priority or name in labels:
                    continue
                if operand_pids is not None and docs[position-1][0]!=operand_pids[i]:
                    continue
                if literal:
                    if isinstance(observed, float) and score.correct(observed, value, "number"):
                        matches.append((abs(observed-value), priority[position], name))
                elif observed == value:
                    matches.append((0, priority[position], name))
            if not matches:
                return None
            labels.append(min(matches)[2])
    target = dict(target, operands=labels)
    decoded, _ = decide_with_pointers(row, target, docs, pointers, score)
    if decoded is None:
        return None
    result, _ = score.norm(decoded[0], "number")
    return (prompt_for(row, docs, pointers=pointers), target) if score.correct(result, answer, "number") else None


def read_standalone_fold(data, held_path, official_test=False):
    official = read(data/"train.csv")
    public = ["question","asked_at","answer_format","unit","options"]
    held_bytes = held_path.read_bytes()
    held = read(io.BytesIO(held_bytes))
    if official_test:
        expected=read(data/"test.csv").loc[:,public]
        if len(official)!=800 or len(held)!=400 or not held.equals(expected) or set(held.index)&set(official.index):
            raise ValueError(f"{held_path} does not match the official test questions")
        return official,held,held_bytes
    if len(official)!=800 or len(held)!=200 or not set(held.index)<=set(official.index):
        raise ValueError(f"{held_path} is not a 200-question subset of the official train")
    if not held.equals(official.loc[held.index,public]):
        raise ValueError(f"{held_path} must contain only the original public question fields")
    return official.loc[~official.index.isin(held.index)],held,held_bytes


def additional_operations(sample,days):
    spans=sample.get("source_spans")
    if sample["op"]!="difference" or not spans or len(spans)!=2:
        return []
    high,low=sorted(spans,key=lambda span:span["value"],reverse=True)
    if not (math.isfinite(high["value"]) and math.isfinite(low["value"]) and high["value"]>low["value"]>0):
        return []
    a,b=high["value"],low["value"]
    ratio=a/b
    percent=(ratio-1)*100
    if not math.isfinite(percent):
        return []
    first,second=(f"рядом с фразой «{span['anchor']}»" for span in (high,low))
    result=[
        dict(sample,op="ratio",operands=[a,b],answer=format(ratio,".10g"),unit="раз",
             question=f"Во сколько раз величина {first} больше величины {second}?"),
        dict(sample,op="increase",operands=[a,b],answer=format(percent,".10g"),unit="%",
             question=f"На сколько процентов величина {first} больше величины {second}?"),
    ]
    publication_a,publication_b=(days[int(span["pid"])] for span in (high,low))
    distance=abs((publication_a-publication_b).days)
    if distance:
        result.append(dict(sample,op="days",operands=[publication_a.isoformat(),publication_b.isoformat()],
            answer=str(distance),unit="дней",
            question=f"Сколько дней прошло между публикациями с фразами «{high['anchor']}» и «{low['anchor']}»?"))
    return result


def synthetic_distractor_ids(sample, ranked, days, bodies):
    cited = {int(pid) for pid in sample["evidence"]}
    cutoff = max(days[pid] for pid in cited)
    anchors = [" ".join(str(span.get("anchor", "")).casefold().split()) for span in sample.get("source_spans",[])]
    anchors = [anchor for anchor in anchors if len(anchor)>=8]
    result = []
    for pid in ranked:
        if pid in cited or days[pid]>cutoff:
            continue
        text = " ".join(bodies[pid].casefold().split())
        if any(anchor in text for anchor in anchors):
            continue
        result.append(pid)
        if len(result)==6:
            break
    return result


def calendar_role_samples(train, groups, days, bodies, dates):
    seen = set()
    for row in train.itertuples():
        story = groups.at[row.Index]
        if story in seen:
            continue
        cutoff = date.fromisoformat(row.asked_at)
        pids = list(dict.fromkeys(int(p) for p in row.evidence.split() if days[int(p)]<=cutoff))
        if len(pids)<2:
            continue
        for event_pid in pids:
            full = bodies[event_pid][:2000]
            mentions = [(value,offset) for value,offset,kind in dates(full.lower(),days[event_pid])
                        if kind in (1,2) and value!=days[event_pid] and value<=cutoff]
            if len({value for value,_ in mentions})!=1:
                continue
            event_date, position = mentions[0]
            excerpt = full[max(0,position-54):position+119].strip()
            visible = {value for value,_,kind in dates(excerpt.lower(),days[event_pid])
                       if kind in (1,2) and value!=days[event_pid]}
            if visible!={event_date}:
                continue
            other = next((p for p in pids if p!=event_pid and days[p]!=event_date),None)
            if other is None:
                continue
            lead = bodies[other][:165].strip()
            pub_anchor, event_anchor = (" ".join(text.split()[:8]).strip('«» .!?,') for text in (lead,excerpt))
            if min(len(pub_anchor),len(event_anchor))<16 or pub_anchor==event_anchor:
                continue
            publication = days[other]
            question = (f'Сколько дней между датой публикации с фразой «{pub_anchor}» '
                        f'и датой, прямо указанной в тексте с фразой «{event_anchor}»?')
            yield dict(story_group=story,question=question,asked_at=row.asked_at,unit="дней",op="days",
                answer=str(abs((publication-event_date).days)),calendar_roles=True,evidence=[other,event_pid],
                operands=[publication.isoformat(),event_date.isoformat()],operand_pids=[other,event_pid],
                passages={str(other):lead,str(event_pid):excerpt},
                source_spans=[dict(pid=other,anchor=pub_anchor),dict(pid=event_pid,anchor=event_anchor)])
            seen.add(story)
            break


def synthetic_target(sample,days,score,pointer_dates=None,distractors=(),bodies=None,rng=None):
    pids=[int(p) for p in sample["evidence"]]
    day=sample.get("asked_at",max(days[p] for p in pids).isoformat())
    row=SimpleNamespace(question=sample["question"],unit=sample["unit"],answer_format="number",asked_at=day)
    docs=[(p,days[p],compact_excerpt(row.question,sample["passages"][str(p)],"number",180)) for p in pids]
    operands=sample.get("operands") or [r["value"] for r in sample["source_spans"]]
    op={"difference":"sub","sum":"add"}.get(sample["op"],sample["op"])
    atoms={v for _,_,text in docs for v in quantities(text)}
    possible={pub for _,pub,_ in docs}
    if sample.get("calendar_roles"):
        possible.update(value for _,pub,text in docs for value,_,kind in pointer_dates(text.lower(),pub) if kind in (1,2))
    value=execute(op,operands,atoms,possible,score,row.unit,exact=op in {"ratio","increase","days"})
    if value is None or not score.correct(value,float(sample["answer"]),"number"):
        return None
    evidence = set(pids)
    if distractors:
        docs.extend((pid,days[pid],compact_excerpt(row.question,bodies[pid],"number",120)) for pid in distractors)
        rng.shuffle(docs)
        pids = [pid for pid,_,_ in docs]
    citations = [i for i,pid in enumerate(pids,1) if pid in evidence]
    target=dict(answer=sample["answer"],citations=citations,op=op,operands=operands)
    if pointer_dates is not None:
        example = pointer_example(row, docs, target, score, pointer_dates,sample.get("operand_pids"))
        return (*example, pids) if example else None
    return prompt_for(row,docs),target,pids


def build_supervision(output=OUT, fit_contexts=None, held_path=None, context_budget=32, official_test=False,
                      extended_ops=False, proof_targets=False, operand_pointers=False, narrow_numeric=False,
                      synthetic_distractors=False, calendar_role_examples=False):
    proof_targets = proof_targets or operand_pointers
    if context_budget not in (32,64) or (context_budget==64 and fit_contexts is None):
        raise ValueError("A context budget of 64 requires nested packed training rankings")
    if official_test and held_path is None:
        raise ValueError("Official test mode needs an explicit public question file")
    if narrow_numeric and (not operand_pointers or context_budget != 64):
        raise ValueError("Narrow numeric contexts need operand pointers and a general source budget of 64")
    if synthetic_distractors and (fit_contexts is None or not operand_pointers):
        raise ValueError("Synthetic distractors need nested training rankings and operand pointers")
    if calendar_role_examples and not operand_pointers:
        raise ValueError("Calendar roles need source-bound operand pointers")
    output.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    sys.path[:0]=[str(data),str(next(INPUT.rglob("quantities.py")).parent)]
    import score
    from quantities import dates

    if held_path is None:
        archive=next(INPUT.rglob("isolated-readers.zip"))
        with zipfile.ZipFile(archive) as bundle:
            fit_bytes,held_bytes=[bundle.read("reference/2b/data/"+n) for n in ("train.csv","test.csv")]
            train,held=[read(io.BytesIO(raw)) for raw in (fit_bytes,held_bytes)]
            readers=[read(io.BytesIO(bundle.read(name.removesuffix(".csv")+"-oof.csv"))) for name,_ in FILES]
        provenance=dict(input_archive_sha256=sha256(archive.read_bytes()).hexdigest())
    else:
        if fit_contexts is None:
            raise ValueError("A standalone fold needs its own nested training contexts")
        train,held,held_bytes=read_standalone_fold(data,held_path,official_test=official_test)
        readers=[]
        provenance=dict(held_questions_sha256=sha256(held_bytes).hexdigest())
    groups=read(data/"train_groups.csv")["group"]
    expected=(800,400) if official_test else (600,200)
    assert (len(train),len(held))==expected and "answer" not in held.columns
    if not official_test:
        assert set(groups.loc[train.index]).isdisjoint(groups.loc[held.index])
    assert all(set(table.index)==set(train.index) for table in readers)
    if fit_contexts is not None:
        fit_contexts=json.loads(fit_contexts.read_text())
        assert set(fit_contexts)==set(train.index)
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    days={key:date.fromisoformat(str(value)) for key,value in posts.date.items()}
    bodies=posts.text.to_dict()
    staged=output/"records.jsonl"
    by_format=Counter()
    by_operator=Counter()
    pointer_rejected=Counter()
    distractor_counts = []
    mixed_date_count = 0
    rng=random.Random(42)
    make_target=proof_target if proof_targets else target_for
    with staged.open("w") as file:
        for row in train.itertuples():
            budget = 32 if narrow_numeric and row.answer_format == "number" else context_budget
            cutoff=date.fromisoformat(row.asked_at)
            refs=[int(p) for p in row.evidence.split() if days[int(p)]<=cutoff]
            retrieval=Counter()
            for frame in readers:
                for rank,p in enumerate(map(int,frame.at[row.Index,"evidence"].split())):
                    if days[p]<=cutoff:
                        retrieval[p]+=1/(1+rank)
            if fit_contexts is None:
                pids=list(dict.fromkeys([*refs[:4],*(p for p,_ in retrieval.most_common())]))[:10]
                rng.shuffle(pids)
            else:
                pids=list(dict.fromkeys(p for p in fit_contexts[row.Index] if days[p]<=cutoff))[:budget]
                for p in refs[:4]:
                    if p not in pids:
                        if len(pids)==budget:
                            remove=next((i for i in range(len(pids)-1,-1,-1) if pids[i] not in refs),
                                        next(i for i in range(len(pids)-1,-1,-1) if pids[i] not in refs[:4]))
                            pids.pop(remove)
                        pids.insert(rng.randrange(len(pids)+1),p)
            docs=[(p,days[p],packed_excerpt(row,bodies[p],i) if fit_contexts is not None else
                   compact_excerpt(row.question,bodies[p],row.answer_format,160)) for i,p in enumerate(pids)]
            target=make_target(row,docs,set(refs),score,dates)
            if target is None:
                continue
            if operand_pointers and row.answer_format == "number":
                example = pointer_example(row, docs, target, score, dates)
                if example is None:
                    pointer_rejected["official"] += 1
                    continue
                prompt, target = example
            else:
                prompt = prompt_for(row,docs)
            file.write(json.dumps(dict(qid=row.Index,story_group=groups[row.Index],answer_format=row.answer_format,
                prompt=prompt,target=target,post_ids=pids,level=row.level,synthetic=False),
                ensure_ascii=False)+"\n")
            by_format[row.answer_format]+=1
            by_operator[target["op"]]+=1
    samples_file = next(INPUT.rglob("constructed.jsonl"),None)
    if samples_file or calendar_role_examples:
        fit_groups=set(groups.loc[train.index])
        ranked_by_group = defaultdict(Counter)
        if synthetic_distractors:
            for key,ranking in fit_contexts.items():
                group = groups.at[key]
                for rank,pid in enumerate(ranking[:48]):
                    ranked_by_group[group][pid] += 1/(rank+1)
            ranked_by_group = {group:[pid for pid,_ in ranks.most_common()] for group,ranks in ranked_by_group.items()}
        samples = []
        if samples_file:
            for name in ("constructed.jsonl","train.jsonl"):
                samples.extend(json.loads(line) for line in (samples_file.parent/name).read_text().splitlines())
        if calendar_role_examples:
            samples.extend(calendar_role_samples(train,groups,days,bodies,dates))
        added=0
        with staged.open("a") as file:
            for sample in samples:
                if held_path is not None and sample["story_group"] not in fit_groups:
                    continue
                assert sample["story_group"] in fit_groups
                variants=[sample]
                if extended_ops and not sample.get("calendar_roles"):
                    variants.extend(additional_operations(sample,days))
                distractors = synthetic_distractor_ids(sample,ranked_by_group[sample["story_group"]],days,bodies) if synthetic_distractors else ()
                for variant in variants:
                    built=synthetic_target(variant,days,score,dates if operand_pointers else None,distractors,bodies,rng)
                    if built is None:
                        if operand_pointers:
                            pointer_rejected["synthetic"] += 1
                        continue
                    prompt,target,pids=built
                    file.write(json.dumps(dict(qid=f"synthetic-{added}",story_group=variant["story_group"],
                        answer_format="number",prompt=prompt,target=target,post_ids=pids,
                        level="medium",synthetic=True),ensure_ascii=False)+"\n")
                    added+=1
                    by_operator[target["op"]]+=1
                    mixed_date_count+=bool(variant.get("calendar_roles"))
                    if synthetic_distractors:
                        distractor_counts.append(len(distractors))
        by_format["number"]+=added
    (output/"held-questions.csv").write_bytes(held_bytes)
    if held_path is not None and not official_test:
        split=output/"story-split.zip"
        with zipfile.ZipFile(split,"w",compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("reference/2b/data/train.csv",train.to_csv())
            archive.writestr("reference/2b/data/test.csv",held_bytes)
        provenance["story_split_sha256"]=sha256(split.read_bytes()).hexdigest()
    summary=dict(official_fit=len(train),official_held=len(held),generated=sum(by_format.values()),
                 source_budget=context_budget if fit_contexts is not None else 10,
                 extended_ops=extended_ops,proof_targets=proof_targets,
                 record_sha256=sha256(staged.read_bytes()).hexdigest(),
                 **provenance,formats=dict(by_format),operators=dict(by_operator))
    if operand_pointers:
        summary.update(operand_pointers=True, pointer_rejected=dict(pointer_rejected))
    if narrow_numeric:
        summary["numeric_source_budget"] = 32
    if synthetic_distractors:
        summary.update(synthetic_distractors=True, synthetic_distractor_counts=dict(Counter(distractor_counts)))
    if calendar_role_examples:
        summary["calendar_role_examples"] = mixed_date_count
    (output/"metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary,flush=True)
    return staged


if __name__=="__main__":
    import argparse

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-contexts",type=Path)
    parser.add_argument("--held-questions",type=Path)
    parser.add_argument("--context-budget",type=int,choices=(32,64),default=32)
    parser.add_argument("--official-test",action="store_true")
    parser.add_argument("--extended-ops",action="store_true")
    parser.add_argument("--proof-targets",action="store_true")
    parser.add_argument("--operand-pointers",action="store_true")
    parser.add_argument("--narrow-numeric",action="store_true")
    parser.add_argument("--synthetic-distractors",action="store_true")
    parser.add_argument("--calendar-role-examples",action="store_true")
    args=parser.parse_args()
    build_supervision(fit_contexts=args.fit_contexts,held_path=args.held_questions,
                      context_budget=args.context_budget,official_test=args.official_test,extended_ops=args.extended_ops,
                      proof_targets=args.proof_targets,operand_pointers=args.operand_pointers,narrow_numeric=args.narrow_numeric,
                      synthetic_distractors=args.synthetic_distractors,calendar_role_examples=args.calendar_role_examples)

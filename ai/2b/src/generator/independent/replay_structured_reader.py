"""Verify structured reader predictions and try a question-specific proof gate."""

import argparse
from collections import Counter
from datetime import date
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

import pandas as pd

from isolated_reader_vote import pairwise_ci
from isolated_structured_reader import NUMBER, compact_excerpt, decide, excerpts, expected_operation, extract, quantities, read, words


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
sys.path[:0] = [str(DATA), str(ROOT / "overnight")]
import score
import submission
from quantities import dates


REPORT = re.compile(r"когда (?:впервые )?(?:сообщил|опубликовал|рассказал|написал)|"
                    r"когда (?:появилась|вышла) (?:первая )?(?:первая |эта )?(?:новость|публикация)")
PLANNED = re.compile(r"планир|состоится|откроется|должн|назнач|намеч|ожида|стартует")
UNITS = (
    (r"руб|₽", r"руб|₽|тысяч|миллион"),
    (r"челов|люде|жител|пассаж", r"челов|люде|жител|пассаж"),
    (r"процен|%", r"процен|%"),
    (r"метр|км|мм|см", r"метр|км|мм|см"),
)


def verify_intent(row,result,accepted,documents):
    if not accepted:
        return "missing proof"
    answer,refs=accepted
    before=[int(p) for p in refs.split()]
    supported=[(day,text) for p,day,text in documents if p in before]
    question=row.question.lower().replace("ё","е")
    subject=words(question)
    if max((len(subject&words(text))/max(1,len(subject)) for _,text in supported),default=0)<.14:
        return "weak entity match"
    if row.answer_format=="date":
        requested=date.fromisoformat(answer)
        if REPORT.search(question) and all(day!=requested for day,_ in supported):
            return "event date in publication question"
        if requested>date.fromisoformat(row.asked_at) and not PLANNED.search(question):
            return "future date without planning cue"
    if row.answer_format=="number":
        expected=expected_operation(question)
        operator=result.get("op")
        if expected=="interval" and operator not in {"days","weeks","months","years"}:
            return "literal number for interval"
        if expected and expected!="interval" and operator!=expected:
            return "different operation"
        unit=next((target for u,target in UNITS if re.search(u,row.unit.lower())),None)
        if operator in (None,"literal") and unit:
            value=float(answer)
            for _,text in supported:
                for match in NUMBER.finditer(text):
                    fragment=text[match.start():match.end()+30].lower()
                    if re.search(unit,fragment) and any(score.correct(x,value,"number") for x in quantities(fragment)):
                        return None
            return "number without matching unit"
    return None


def answers_agree(first,second,answer_format):
    a,valid_a=score.norm(first,answer_format)
    b,valid_b=score.norm(second,answer_format)
    if not valid_a or not valid_b:
        return False
    if isinstance(a,float) and isinstance(b,float):
        return math.isfinite(a) and math.isfinite(b) and math.isclose(a,b,rel_tol=.001)
    return a==b


def consensus_answer(base,first,second,answer_format):
    if not first or not second or not answers_agree(first["answer"],second["answer"],answer_format):
        return base
    refs_a=first["evidence"].split()
    refs_b=second["evidence"].split()
    shared=sorted(set(refs_a)&set(refs_b),key=lambda p:(refs_a.index(p)+refs_b.index(p),int(p)))
    if not shared:
        return base
    previous=base[1].split()
    if answers_agree(base[0],first["answer"],answer_format) and answers_agree(base[0],second["answer"],answer_format):
        merged=list(dict.fromkeys([*previous,*shared]))
        return base[0]," ".join(merged[:5])
    if answer_format in {"number","date"} and not (first["exact"] or second["exact"]):
        return base
    preferred=second if second["exact"] and not first["exact"] else first
    required=preferred["evidence"].split() if preferred["exact"] else []
    return preferred["answer"]," ".join(list(dict.fromkeys([*shared,*required]))[:5])


def replay(folder,mode,numbers_only=False,output=None,consensus_with=None):
    questions=read(folder/"held-questions.csv")
    shadow=read(folder/"shadow.csv")
    corpus=pd.read_parquet(DATA/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    day={p:date.fromisoformat(str(d)) for p,d in corpus.date.items()}
    bodies=corpus.text.to_dict()
    traces=[json.loads(line) for line in (folder/"generations.jsonl").read_text().splitlines()]
    generated=questions.loc[questions.answer_format=="number"] if numbers_only else questions
    expected_count=82 if numbers_only else 200
    if [r["qid"] for r in traces]!=list(generated.index) or len(traces)!=expected_count:
        raise ValueError(f"Replay requires the complete frozen {expected_count}-question sequence")
    direct,checked,guarded,exact=(shadow.copy() for _ in range(4))
    proposals={}
    reject=Counter()
    for row,trace in zip(generated.itertuples(),traces):
        documents=[]
        for rank,pid in enumerate(trace["candidates"]):
            source=bodies[pid]
            if mode=="packed":
                snippet=compact_excerpt(row.question,source,row.answer_format,160 if rank<8 else 105)
            elif mode=="long":
                snippet=compact_excerpt(row.question,source,row.answer_format)
            else:
                snippet=excerpts(row.question,source,row.answer_format)
            documents.append((pid,day[pid],snippet))
        assert all(pub<=date.fromisoformat(row.asked_at) for _,pub,_ in documents)
        parsed=extract(trace["response"])
        raw,supported=decide(row,parsed,documents,score,dates)
        if raw:
            direct.loc[row.Index]=raw
            proposals[row.Index]=dict(answer=raw[0],evidence=raw[1],exact=False)
        if not supported:
            continue
        checked.loc[row.Index]=supported
        reason=verify_intent(row,parsed,supported,documents)
        if reason is None:
            guarded.loc[row.Index]=supported
        else:
            reject[reason]+=1
        _,exact_proof=decide(row,parsed,documents,score,dates,exact=True)
        if exact_proof and verify_intent(row,parsed,exact_proof,documents) is None:
            exact.loc[row.Index]=exact_proof
            proposals[row.Index]=dict(answer=exact_proof[0],evidence=exact_proof[1],exact=True)
    for name,pred in (("direct",direct),("checked",checked)):
        if not pred.equals(read(folder/f"{name}.csv")):
            raise ValueError(f"{name} cannot be reproduced from the saved prompts and outputs")
    output=output or folder
    output.mkdir(parents=True,exist_ok=True)
    held_sha=sha256((folder/"held-questions.csv").read_bytes()).hexdigest()
    shadow_sha=sha256((folder/"shadow.csv").read_bytes()).hexdigest()
    proposal_export=dict(held_sha256=held_sha,shadow_sha256=shadow_sha,proposals=proposals)
    (output/"replayed-proposals.json").write_text(json.dumps(proposal_export,ensure_ascii=False)+"\n")
    new_variants={"intent-checked":guarded,"exact-proof":exact}
    if consensus_with is not None:
        previous=json.loads(consensus_with.read_text())
        other=previous["proposals"]
        if (previous["held_sha256"],previous["shadow_sha256"])!=(held_sha,shadow_sha) or not (
                set(other)<=set(questions.index)):
            raise ValueError(f"{consensus_with} does not match the held fold and baseline")
        consensus=shadow.copy()
        for key in proposals.keys()&other.keys():
            consensus.loc[key]=consensus_answer(tuple(shadow.loc[key]),proposals[key],other[key],
                                               questions.at[key,"answer_format"])
        new_variants["consensus"]=consensus
    for name,pred in new_variants.items():
        out=output/f"{name}.csv"
        pred.to_csv(out)
        assert not submission.validate_rows(submission.read_csv(out,["qid","answer","evidence"],exact=True),
            submission.read_csv(folder/"held-questions.csv",["qid","answer_format"]),set(bodies))
        assert all(day[int(pid)]<=date.fromisoformat(questions.at[key,"asked_at"])
                   for key,row in pred.iterrows() for pid in row.evidence.split())
    gold={r["id"]:r for r in score.load_gold([str(DATA/"train.csv")]) if r["id"] in questions.index}
    groups=read(DATA/"train_groups.csv")["group"]
    format_keys={fmt:list(rows.index) for fmt,rows in questions.groupby("answer_format",sort=True)}
    report=dict(rejected=dict(reject),variants={})
    baseline=None
    for name,pred in {"shadow":shadow,"direct":direct,"checked":checked,**new_variants}.items():
        grades={key:score.score_item(item,dict(answer=pred.at[key,"answer"],evidence=pred.at[key,"evidence"].split()))
                for key,item in gold.items()}
        rows=list(grades.values())
        if baseline is None:
            baseline=grades
        report["variants"][name]=dict(S=score.total(rows),correct=sum(r["a"]>0 for r in rows),
            changes=int((pred!=shadow).any(axis=1).sum()),
            paired_ci95=pairwise_ci(baseline,grades,groups),
            level={level:score.total([row for row in rows if row["level"]==level]) for level in score.W},
            format={fmt:score.total([grades[key] for key in keys]) for fmt,keys in format_keys.items()})
    report["intent_checked_sha256"]=sha256((output/"intent-checked.csv").read_bytes()).hexdigest()
    report["exact_proof_sha256"]=sha256((output/"exact-proof.csv").read_bytes()).hexdigest()
    if consensus_with is not None:
        report["consensus_sha256"]=sha256((output/"consensus.csv").read_bytes()).hexdigest()
    (output/"intent-replay.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--mode",choices=("short","long","packed"),required=True)
    parser.add_argument("--numbers-only",action="store_true")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--consensus-with",type=Path)
    args=parser.parse_args()
    replay(args.folder,args.mode,args.numbers_only,args.output,args.consensus_with)

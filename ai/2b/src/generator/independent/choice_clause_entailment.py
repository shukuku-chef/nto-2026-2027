"""Compare verification of a whole answer with verification of each of its claims."""

from collections import defaultdict
from datetime import date
from hashlib import file_digest,sha256
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from yesno_entailment import REVISION, acquire, infer, read, terms


INPUT=Path("/kaggle/input")
OUT=Path("/kaggle/working/choice-clause-entailment")
SEED=8593
LABELS="abcd"
OPTION_LABEL=re.compile(r"^\s*[abcdабвг]\s*[:.)]\s*",re.I)
BREAK=re.compile(r"(?<=[.!?])\s+|\n+")
CLAUSE=re.compile(r";\s*|(?<=[.!?])\s+|,\s*(?:а\s+|однако\s+|при\s+этом\s+|тогда\s+как\s+)",re.I)
PREDICATE=re.compile(r"был\w*|стал\w*|увелич|назнач|план|состав|состоял|прош|откры|сниз|вырос|"
                     r"вход|провод|располож|явля|включ|предусмотр|закры|работа|стро|отмен|обнов",re.I)


def pieces(option):
    parts=[s.strip(" .,:;") for s in CLAUSE.split(option) if s.strip(" .,:;")]
    if 1<len(parts)<=3 and all(len(terms(s))>=3 and PREDICATE.search(s) for s in parts):
        return parts
    return [option]


def premise(text,question,option):
    lines=[line.strip() for line in BREAK.split(text) if line.strip()][:45]
    topic=terms(question)
    variant=terms(option)
    if not lines:
        return "",0.

    def weight(i):
        words=terms(lines[i])
        return (.70*len(words&topic)/max(1,len(topic))+.30*len(words&variant)/max(1,len(variant)))/(1+len(lines[i])/340)

    first=sorted(range(len(lines)),key=lambda i:(-weight(i),i))[:2]
    return " ".join(lines[i][:160] for i in sorted(first)),max(weight(i) for i in first)


def ranking(options,records,probabilities,docs,decompose):
    answers=[]
    for z,segments in enumerate(options):
        parts=segments[1:] if decompose and len(segments)>2 else segments[:1]
        indices,topics=records[z]
        use=[segments.index(p) for p in parts]
        scores=probabilities[indices[:,use]]
        affinity=np.asarray(topics)[:,None]
        evidence=(scores[:,:,0]-.62*scores[:,:,1])*(.72+.28*affinity)-.012*np.arange(len(docs))[:,None]
        best=evidence.max(0)
        same=evidence.min(1)
        value=.57*best.min()+.19*best.mean()+.24*same.max()
        best_sources=[docs[int(evidence[:,col].argmax())] for col in range(evidence.shape[1])]
        more=[docs[i] for i in np.argsort(-same,kind="stable")]
        citations=list(dict.fromkeys([*best_sources,*more]))[:5]
        answers.append((LABELS[z],float(value),citations))
    return sorted(answers,key=lambda x:(-x[1],x[0]))


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    sys.path.insert(0,str(data))
    import score
    import submission

    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    gold={r["id"]:r for r in score.load_gold([str(data/"train.csv")])}
    groups=read(data/"train_groups.csv").group.loc[train.index]
    origin=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    queries=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    rank_file=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="trained-background-merge")
    raw=rank_file.read_bytes()
    checksum=sha256(raw).hexdigest()
    assert checksum==json.loads(rank_file.with_name("metrics.json").read_bytes())["sha256"]["ranks"]
    ranks=json.loads(raw)
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    days={p:date.fromisoformat(str(d)[:10]) for p,d in posts.date.items()}
    pairs=[]
    packets={}
    for row in queries.itertuples():
        if row.answer_format!="choice":
            continue
        k=row.Index
        values=[OPTION_LABEL.sub("",v).strip() for v in json.loads(row.options)]
        if min(map(lambda v:len(terms(v)),values))<3 or sum(bool(PREDICATE.search(v)) for v in values)<2:
            continue
        docs=ranks[k]["background"][:8]
        assert all(days[p]<=date.fromisoformat(row.asked_at) for p in docs)
        options=[[v,*pieces(v)] if len(pieces(v))>1 else [v] for v in values]
        records={}
        for i,parts in enumerate(options):
            jobs,concerns=[],[]
            for p in docs:
                snippet,quality=premise(posts.at[p,"text"],row.question,values[i])
                start=len(pairs)
                pairs.extend((snippet,h[:190]) for h in parts)
                jobs.append(list(range(start,len(pairs))))
                concerns.append(quality)
            records[i]=np.asarray(jobs,dtype=int),concerns
        packets[k]=options,records,docs
    print("NTO_CHOICE_NLI_READY",len(packets),len(pairs),flush=True)
    probabilities=infer(pairs)
    formed={}
    arms={mode:origin.copy() for mode in ("whole","clauses","guarded")}
    for k,(options,records,docs) in packets.items():
        full=ranking(options,records,probabilities,docs,False)
        clauses=ranking(options,records,probabilities,docs,True)
        formed[k]={"whole":full[:1],"clauses":clauses[:1]}
        for name,offers in (("whole",full),("clauses",clauses)):
            candidate,confidence,refs=offers[0]
            arms[name].loc[k]=candidate," ".join(map(str,refs))
            prior=origin.at[k,"answer"]
            margin=confidence-max((s for label,s,_ in offers if label==prior),default=offers[1][1])
            if name=="clauses" and candidate!=prior and confidence>=.55 and margin>=.22:
                arms["guarded"].loc[k]=candidate," ".join(map(str,refs))

    def measure(frame):
        return {k:score.score_item(item,dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split()))
                for k,item in gold.items()}
    baseline=measure(origin)
    scope=train.index.intersection(packets)
    compare=measure(arms["whole"])
    report=dict(baseline=score.total(baseline.values()),scope=len(scope),test_scope=len(test.index.intersection(packets)),
                decomposed=sum(any(len(v)>1 for v in packets[k][0]) for k in scope),retrieval_sha256=checksum,
                model_revision=REVISION,seed=SEED,arms={})
    for name,frame in arms.items():
        files={}
        for part,questions in (("train",train),("test",test)):
            path=OUT/f"{name}-{part}.csv"
            out=frame.loc[questions.index]
            out.to_csv(path)
            assert all(days[int(p)]<=date.fromisoformat(questions.at[k,"asked_at"]) for k,r in out.evidence.items() for p in r.split())
            assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            if part=="test":
                assert out.index.equals(read(data/"sample_submission.csv").index)
            files[part]=dict(changes=int(out.ne(origin.loc[out.index]).any(axis=1).sum()),sha256=sha256(path.read_bytes()).hexdigest())
        after=measure(frame)
        clusters=defaultdict(lambda:np.zeros(3))
        for k,r in baseline.items():
            clusters[groups[k]]+=r["w"]*np.array([after[k]["s"]-r["s"],after[k]["s"]-compare[k]["s"],1.])
        values=np.array(list(clusters.values()))
        sample=values[np.random.default_rng(SEED).integers(len(values),size=(1200,len(values)))].sum(1)
        ci=np.quantile(100*sample[:,:2]/sample[:,2:3],[.025,.975],axis=0).T.tolist()
        report["arms"][name]=dict(S=score.total(after.values()),
                                  correct=sum(after[k]["a"]>0 for k in scope),files=files,CI=ci[0],effect=ci[1])
    blob=json.dumps(formed,sort_keys=True).encode()
    (OUT/"candidates.json").write_bytes(blob)
    report["candidates_sha256"]=sha256(blob).hexdigest()
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_CHOICE_NLI_RESULT",{name:stats["S"] for name,stats in report["arms"].items()},flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=4):
        run()

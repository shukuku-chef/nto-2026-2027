"""Use an earlier companion question to verify a calendar endpoint."""
from datetime import date
from hashlib import file_digest
import json
from pathlib import Path
import re
import sys

import pandas as pd

C=Path("/content")
ASSETS=C/"nto-fourth-linear/assets/reference/2b/overnight"
DATA=ASSETS/"data"
OUT=C/"sibling-interval"
sys.path[:0]=[str(C/"pool-latent"),str(C/"nto-frontier"),str(DATA),str(ASSETS)]
import score
import submission
from compact_pointer import events,operator
from quantities import dates as date_mentions

TEMPLATE=re.compile(r"между|прош[лё]|с момента|со дня|от момента|от .* до |отделя",re.I)
STEM=re.compile(r"[а-яa-z0-9]{3,}",re.I)
STOP=("какого","какой","когда","какая","дата","между","прошло","состоянию","этом","дней","месяцев","сколько")


def words(text):
    return {x[:6] for x in STEM.findall(text.lower().replace("ё","е"))}-{x[:6] for x in STOP}


def ratio(a,b):
    return len(a&b)/max(1,len(a))


def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def duration(a,b,unit):
    if unit=="days":
        return (b-a).days
    months=(b.year-a.year)*12+b.month-a.month-(b.day<a.day)
    return months if unit=="months" else months//12


def row_score(label,row):
    return score.score_item(label,{"answer":row.answer,"evidence":row.evidence.split()})


def run():
    OUT.mkdir(exist_ok=True)
    file=C/"story-neighbors/neighbors.json"
    with file.open("rb") as stream:
        assert file_digest(stream,"sha256").hexdigest()==json.loads((file.parent/"metrics.json").read_text())["sha256"]
    neighbors=json.loads(file.read_text())
    train,test=[read(DATA/f"{p}.csv") for p in ("train","test")]
    questions=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    q={row.Index:row for row in questions.itertuples()}
    incumbent=pd.concat([read(C/"pool-followup-results"/f"pool-followup{s}.csv") for s in ("-oof","")])
    ranked=json.loads((C/"independent-retrieval/ranks.json").read_text())
    posts=pd.read_parquet(DATA/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    timestamp={p:date.fromisoformat(str(d)) for p,d in posts.date.items()}
    text=posts.text.to_dict()
    archive={k:(r.answer,[int(p) for p in r.evidence.split()]) for k,r in incumbent.iterrows()}
    claims={}

    def find(k):
        row=q[k]
        unit=operator(row.unit)
        if row.answer_format!="number" or unit is None or not TEMPLATE.search(row.question):
            return
        left,right=map(words,events(row.question))
        if left==right or not left or not right:
            return
        asked=date.fromisoformat(row.asked_at)
        # A companion query must itself have been asked by the target cutoff.
        # Its inferred date must appear in one of its cited publications.
        source=set(archive[k][1])
        options=[]
        for j,similar in neighbors[k]["neighbors"]:
            other=q[j]
            if similar<.78 or other.answer_format!="date" or other.asked_at>row.asked_at:
                continue
            try:
                dt=date.fromisoformat(archive[j][0])
            except ValueError:
                continue
            if dt>asked:
                continue
            query=words(other.question)
            similarities=[ratio(left,query),ratio(right,query)]
            endpoint=int(similarities[1]>similarities[0])
            if similarities[endpoint]<.22 or abs(similarities[0]-similarities[1])<.12:
                continue
            for p in archive[j][1]:
                if timestamp[p]>asked:
                    continue
                support={value for value,_,_ in date_mentions(text[p].lower(),timestamp[p])}
                if dt in support:
                    options.append((dt,p,endpoint,similar,similarities[endpoint]))
        if not options:
            return
        endpoints=[left,right]
        hypotheses={}
        target_docs=list(dict.fromkeys([*archive[k][1],*ranked[k]["expansion"][:15]]))
        for dt,p,e,sim,quality in options:
            for rank,other_p in enumerate(target_docs):
                if timestamp[other_p]>asked:
                    continue
                for d,pos,kind in date_mentions(text[other_p].lower(),timestamp[other_p]):
                    if d>asked or (e==0 and dt>=d) or (e==1 and d>=dt):
                        continue
                    snippet=text[other_p][max(0,pos-260):pos+360] if kind else text[other_p][:1300]
                    topic=words(snippet)
                    role=ratio(endpoints[1-e],topic)
                    if role<.24:
                        continue
                    value=duration(*sorted((dt,d)),unit)
                    utility=(.5*quality+.5*role)*sim/(1+.08*rank)+.08*(other_p in source)
                    proof=list(dict.fromkeys([p,other_p,*archive[k][1]]))[:5]
                    best=hypotheses.get(value)
                    if best is None or utility>best[0]:
                        hypotheses[value]=(utility,proof,sim,quality,role)
        if hypotheses:
            return sorted(hypotheses.items(),key=lambda z:(-z[1][0],z[0]))[:12]

    policies=("direct","guarded")
    result={name:incumbent.copy() for name in policies}
    for k in questions.index:
        options=find(k)
        if not options:
            continue
        claims[k]=options
        val,(utility,proof,sim,from_other,role)=options[0]
        result["direct"].loc[k]=[str(val)," ".join(map(str,proof))]
        gap=utility-(options[1][1][0] if len(options)>1 else 0.)
        if sim>=.93 and gap>=.14 and from_other>=.33 and role>=.33:
            result["guarded"].loc[k]=[str(val)," ".join(map(str,proof))]

    # Freeze all choices before joining any target answers for measurement.
    (OUT/"candidate-intervals.json").write_text(json.dumps(claims,sort_keys=True))
    gold={g["id"]:g for g in score.load_gold([str(DATA/"train.csv")])}
    baseline=[row_score(gold[k],incumbent.loc[k]) for k in train.index]
    stats={"eligible":len(set(claims)&set(train.index)),"eligible_test":len(set(claims)&set(test.index)),
           "baseline":score.total(baseline),"variants":{}}
    stats["available_correct"]=sum(any(score.correct(float(v),score.norm(gold[k]["answer"],"number")[0],"number")
                                      for v,_ in vals) for k,vals in claims.items() if k in gold)
    for name,pred in result.items():
        valid=[row_score(gold[k],pred.loc[k]) for k in train.index]
        test_changes=int(pred.loc[test.index].ne(incumbent.loc[test.index]).any(axis=1).sum())
        stats["variants"][name]={"score":score.total(valid),"test_changes":test_changes,
            "train_changes":int(pred.loc[train.index].ne(incumbent.loc[train.index]).any(axis=1).sum())}
        for part,frame in [("train",train),("test",test)]:
            p=OUT/f"{name}-{part}.csv"
            pred.loc[frame.index].to_csv(p)
            assert all(timestamp[int(pid)]<=date.fromisoformat(frame.at[k,"asked_at"])
                       for k,row in pred.loc[frame.index].iterrows() for pid in row.evidence.split())
            wrong=submission.validate_rows(submission.read_csv(p,["qid","answer","evidence"],exact=True),
                        submission.read_csv(DATA/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            assert not wrong
            if part=="test":
                assert pred.loc[frame.index].index.equals(read(DATA/"sample_submission.csv").index)
            with p.open("rb") as stream:
                stats["variants"][name][part+"_sha256"]=file_digest(stream,"sha256").hexdigest()
    (OUT/"metrics.json").write_text(json.dumps(stats,indent=2))
    print("NTO_SIBLING_INTERVAL",json.dumps(stats),flush=True)


if __name__=="__main__":
    run()

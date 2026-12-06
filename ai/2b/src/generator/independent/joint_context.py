"""Paired reader experiment with a companion question from the same time slice."""
import argparse
from collections import Counter
import json
from hashlib import file_digest
from pathlib import Path
import re
import sys
import urllib.request

import numpy as np
import pandas as pd

C=Path("/content")
ASSETS=C/"nto-fourth-linear/assets/reference/2b/overnight"
DATA=ASSETS/"data"
OUT=C/"joint-context"
sys.path.insert(0,str(DATA))
import score
import submission

TOKENS=re.compile(r"[а-яa-z0-9]{3,}",re.I)
SENTENCES=re.compile(r"(?<=[.!?])\s+|\n+")
COUNT=36


def words(s):
    return {w[:6] for w in TOKENS.findall(s.lower().replace("ё","е"))}


def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def select(text, questions):
    sentences=[s for s in SENTENCES.split(text) if s.strip()]
    if not sentences:
        return ""
    def relevance(s):
        w=words(s)
        return max(len(w&q)/max(1,len(q)) for q in questions)/(1+len(s)/330)
    ordered=sorted(enumerate(sentences),key=lambda p:-relevance(p[1]))
    return " ".join(s[:280] for _,s in sorted(ordered[:2]))[:440]


def prepare():
    OUT.mkdir(exist_ok=True)
    full=read(DATA/"train.csv")
    train=full.drop(columns=["answer","evidence"])
    groups=read(DATA/"train_groups.csv").group
    posts=pd.read_parquet(DATA/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    prior=json.loads((C/"independent-retrieval/ranks.json").read_text())
    neighbors=json.loads((C/"story-neighbors/neighbors.json").read_text())
    base=read(C/"pool-followup-results/pool-followup-oof.csv")
    jobs=[]
    used=set()
    for k,target in train.sample(frac=1,random_state=20261203).iterrows():
        if target.level=="light" or target.answer_format not in ("number","status","yesno") or groups.at[k] in used:
            continue
        companion=None
        for other,p in neighbors[k]["neighbors"]:
            row=train.loc[other]
            if p>=.9 and row.asked_at<=target.asked_at and row.answer_format!=target.answer_format:
                companion=other
                break
        if companion is None:
            continue
        other=train.loc[companion]
        votes=Counter()
        for key in [k,companion]:
            olds=list(map(int,base.at[key,"evidence"].split()))
            for ids,power in [(olds,1.3),(prior[key]["expansion"][:15],1.)]:
                for rank,p in enumerate(ids):
                    if str(posts.at[p,"date"])<=target.asked_at:
                        votes[p]+=power/(3+rank)
        evidence=[]
        for i,p in enumerate(sorted(votes,key=lambda p:(-votes[p],p))[:12],1):
            evidence.append([i,p,str(posts.at[p,"date"]),select(posts.at[p,"text"],[words(target.question),words(other.question)])])
        assert all(pub<=target.asked_at for _,_,pub,_ in evidence)
        if not evidence:
            continue
        jobs.append({"qid":k,"level":target.level,"target":[target.question,target.answer_format,target.unit,target.asked_at],
                   "companion":[other.question,other.answer_format,other.unit,other.asked_at],
                   "evidence":evidence,"same_cutoff":bool(other.asked_at==target.asked_at)})
        used.add(groups.at[k])
        if len(jobs)==COUNT:
            break
    assert len(jobs)>=12
    path=OUT/"private-packets.json"
    path.write_text(json.dumps(jobs,ensure_ascii=False))
    with path.open("rb") as file:
        sha=file_digest(file,"sha256").hexdigest()
    stats={"stories":len(jobs),"same_cutoff":sum(j["same_cutoff"] for j in jobs),
           "types":dict(Counter(j["target"][1] for j in jobs)),
           "levels":dict(Counter(j["level"] for j in jobs)),"packet_sha256":sha}
    (OUT/"packet-metrics.json").write_text(json.dumps(stats,indent=2))
    print("NTO_JOINT_PREPARED",json.dumps(stats),flush=True)



def grammar(fmt):
    responses={
        "yesno":'"yes" | "no" | "promised" | "no_info"',
        "status":'"done" | "promised" | "postponed" | "cancelled" | "no_info"',
        "number":'number | "promised" | "no_info"',
    }
    return '\n'.join((
        'root ::= "A | " answer " | " cites',
        'answer ::= '+responses[fmt],
        'number ::= "-"? [0-9]+ ("." [0-9]+)?',
        'cites ::= "[" (id ("," id)? ("," id)? ("," id)? ("," id)?)? "]"',
        'id ::= [1-9]',
    ))

def decode(job,joint,port):
    def describe(label,spec):
        text,fmt,unit,cutoff=spec
        return f"{label} ({fmt}, единица {unit or 'без единицы'}, на {cutoff}): {text}"

    sources="\n".join(f"[{i}] {day}: {snippet[:225]}" for i,_,day,snippet in job["evidence"][:9])
    questions=describe("A",job["target"])
    if joint:
        questions += "\n"+describe("B",job["companion"])
    prompt=("<|im_start|>system\nТы отвечаешь по архиву городских публикаций. Сверяй даты и числа. "
            "Пользуйся только публикациями до даты соответствующего вопроса. В цитатах пиши номера в квадратных скобках. "
            "Ответь только на вопрос A. Вопрос B, если есть, нужен как контекст. Формат: A | краткий ответ | [номера публикаций]. "
            "Даты в виде YYYY-MM-DD. Для status: done, promised, postponed, cancelled. Для yesno: yes, no. "
            "Если нельзя установить ответ, напиши no_info.<|im_end|>\n<|im_start|>user\n"
            +sources+"\n"+questions+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    request=urllib.request.Request(f"http://127.0.0.1:{port}/completion",
                data=json.dumps({"prompt":prompt,"n_predict":44,"temperature":0.0,"cache_prompt":True,
                                 "grammar":grammar(job["target"][1])}).encode(),
                headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(request,timeout=900) as resp:
        text=json.load(resp)["content"]
    match=re.search(r"^\s*A\s*\|\s*([^|\n]+)\|([^\n]*)",text,re.M|re.I)
    if not match:
        return {"answer":"skip","evidence":[]}
    answer=match[1].strip().lower().replace(",",".").replace("−","-").replace("\xa0","")
    fmt=job["target"][1]
    if not submission.valid_answer(answer,fmt):
        return {"answer":"skip","evidence":[]}
    identifiers={i:pid for i,pid,_,_ in job["evidence"][:9]}
    refs=list(dict.fromkeys(identifiers[int(i)] for i in re.findall(r"\d+",match[2]) if int(i) in identifiers))[:5]
    return {"answer":answer,"evidence":[] if answer in ("skip","no_info") else refs}


def evaluate(port):
    jobs=json.loads((OUT/"private-packets.json").read_text())
    path=OUT/"constrained-predictions.json"
    record=json.loads(path.read_text()) if path.exists() else []
    assert [r["qid"] for r in record]==[j["qid"] for j in jobs[:len(record)]]
    for j in jobs[len(record):]:
        a=decode(j,False,port)
        b=decode(j,True,port)
        record.append({"qid":j["qid"],"single":a,"joint":b})
        path.write_text(json.dumps(record))
        if len(record)%6==0:
            print("NTO_JOINT_PROGRESS",len(record),flush=True)
    base=read(C/"pool-followup-results/pool-followup-oof.csv")
    labels={r["id"]:r for r in score.load_gold([str(DATA/"train.csv")])}
    result={}
    for name in ("incumbent","single","joint"):
        values=[]
        for r in record:
            qid=r["qid"]
            pred=(dict(answer=base.at[qid,"answer"],evidence=base.at[qid,"evidence"].split())
                  if name=="incumbent" else r[name])
            values.append(score.score_item(labels[qid],pred))
        result[name]=score.summarize(values,boot=3000,seed=42)
    (OUT/"constrained-reader-metrics.json").write_text(json.dumps(result,indent=2))
    print("NTO_JOINT_READ",json.dumps({k:v["S"] for k,v in result.items()}),flush=True)


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("step",choices=["prepare","read"])
    args.add_argument("--port",default=18746,type=int)
    a=args.parse_args()
    prepare() if a.step=="prepare" else evaluate(a.port)

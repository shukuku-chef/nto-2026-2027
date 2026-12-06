"""Compare a frozen reader on retrieved and annotated contexts of equal size."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd


CONTENT = Path("/content")
DATA = CONTENT/"nto-fourth-linear/assets/reference/2b/overnight/data"
OUT = CONTENT/"reader-context-audit"
SEED = 5143
TARGETS = {("heavy","number"):12,("heavy","date"):6,
           ("medium","number"):8,("medium","date"):6}
WORDS = re.compile(r"[а-яa-z0-9]{3,}")
SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
DOCS = 5
sys.path.insert(0,str(DATA))
import score
import submission


def load(name):
    return pd.read_csv(DATA/name,dtype=str,keep_default_na=False).set_index("qid")


def words(text):
    return {w[:6] for w in WORDS.findall(text.lower().replace("ё","е"))}


def excerpt(text, question):
    lines = [t.strip() for t in SENTENCES.split(text) if t.strip()]
    query = words(question)
    best = sorted(range(len(lines)),key=lambda i:(-len(query&words(lines[i])),i))[:2]
    return " ".join(lines[i][:200] for i in sorted(best))


def prepare():
    OUT.mkdir(exist_ok=True)
    train = load("train.csv")
    groups = load("train_groups.csv").group
    docs = pd.read_parquet(DATA/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    ranks = json.loads((CONTENT/"independent-retrieval/ranks.json").read_text())
    counts, records, used = Counter(), [], set()
    rng = np.random.default_rng(SEED)
    for kind in sorted(TARGETS,key=lambda k:(k[1]!="date",k[0])):
        for qid in rng.permutation(train.index):
            row = train.loc[qid]
            group = groups.at[qid]
            if (row.level,row.answer_format)!=kind or group in used:
                continue
            blind = list(dict.fromkeys(ranks[qid]["expansion"]))[:DOCS]
            if len(blind)!=DOCS:
                continue
            evidence = set(map(int,row.evidence.split()))
            if not evidence or not set(evidence).issubset(docs.index):
                continue
            assert all(str(docs.at[p,"date"])<=row.asked_at for p in set(blind)|evidence)
            # Keep all already-retrieved true documents in their original slots.
            with_labels = blind.copy()
            query = words(row.question)
            missing = sorted(evidence-set(blind),key=lambda p:(-len(query&words(docs.at[p,"text"])),p))
            decoys = [i for i,p in enumerate(blind) if p not in evidence]
            for idx,pid in zip(rng.permutation(decoys),missing):
                with_labels[idx] = pid
            records.append(dict(qid=qid,stratum="/".join(kind),group=group,blind=blind,annotated=with_labels,
                                identical=blind==with_labels,annotated_available=len(evidence)))
            counts[kind]+=1
            used.add(group)
            if counts[kind]==TARGETS[kind]:
                break
    assert counts==Counter(TARGETS), counts
    payload = json.dumps(records,sort_keys=True).encode()
    (OUT/"packets.json").write_bytes(payload)
    report = {"packet_sha256":sha256(payload).hexdigest(),"stories":len(records),
              "unchanged_packets":sum(r["identical"] for r in records),"seed":SEED}
    (OUT/"packet-metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_CONTEXT_PREPARED",json.dumps(report),flush=True)


def answer(row, docs, refs, port):
    sources = []
    for i,pid in enumerate(refs,1):
        doc = docs.loc[pid]
        assert str(doc.date)<=row.asked_at
        sources.append(f"[{i}] {doc.date}: {excerpt(doc.text,row.question)}")
    fmt = ("Число без обозначения единицы" if row.answer_format=="number" else "Дата в формате YYYY-MM-DD")
    question = f"Вопрос на {row.asked_at}: {row.question}\nФормат: {fmt}. Единица: {row.unit or 'нет'}."
    prompt = ("<|im_start|>system\nОтветь по городским публикациям на указанную дату. Если вопрос на разность, выбери "
              "две фактические границы или величины и вычисли ответ. Отдельно проверяй дату публикации и дату события. "
              "Если данных недостаточно, верни no_info. Формат ответа: A | ответ | [номера источников]."
              "<|im_end|>\n<|im_start|>user\n"+"\n".join(sources)+"\n"+question+
              "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    value = ('"-"? [0-9]+ ("." [0-9]+)?' if row.answer_format=="number"
             else '[0-9] [0-9] [0-9] [0-9] "-" [0-9] [0-9] "-" [0-9] [0-9]')
    grammar = ('root ::= "A | " value " | [" (id ("," id)? ("," id)? ("," id)? ("," id)?)? "]"\n'
               f'value ::= {value} | "no_info" | "promised"\n'
               f'id ::= [1-{DOCS}]')
    body = dict(prompt=prompt,n_predict=42,temperature=0,grammar=grammar,cache_prompt=True)
    request = Request(f"http://127.0.0.1:{port}/completion",data=json.dumps(body).encode(),
                      headers={"Content-Type":"application/json"})
    with urlopen(request,timeout=900) as response:
        raw=json.load(response)["content"]
    found = re.fullmatch(r"\s*A \| ([^|]+?) \| \[([0-9,]*)\]\s*",raw)
    if not found or not submission.valid_answer(found[1],row.answer_format):
        return {"answer":"skip","evidence":[]}
    observed = [refs[int(i)-1] for i in found[2].split(",") if i and 0<int(i)<=len(refs)]
    return {"answer":found[1],"evidence":list(dict.fromkeys(observed)) if found[1]!="no_info" else []}


def evaluate(port):
    packets = json.loads((OUT/"packets.json").read_text())
    train = load("train.csv")
    docs = pd.read_parquet(DATA/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    path = OUT/"paired-predictions.json"
    predictions = json.loads(path.read_text()) if path.exists() else []
    assert [r["qid"] for r in predictions]==[r["qid"] for r in packets[:len(predictions)]]
    for i,r in enumerate(packets[len(predictions):],start=len(predictions)):
        pair = {"qid":r["qid"]}
        for arm in (("blind","annotated") if i%2==0 else ("annotated","blind")):
            other = "blind" if arm=="annotated" else "annotated"
            pair[arm] = pair[other] if r["identical"] and other in pair else answer(train.loc[r["qid"]],docs,r[arm],port)
        predictions.append(pair)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(predictions))
        tmp.replace(path)
        print("NTO_CONTEXT_PROGRESS",len(predictions),flush=True)
    summarize(packets,predictions)


def summarize(packets,predictions):
    reference = {g["id"]:g for g in score.load_gold([str(DATA/"train.csv")])}
    base = pd.read_csv(CONTENT/"pool-followup-results/pool-followup-oof.csv",dtype=str,keep_default_na=False).set_index("qid")
    metrics = defaultdict(lambda:defaultdict(list))
    for r,p in zip(packets,predictions,strict=True):
        qid=r["qid"]
        assert qid==p["qid"]
        item = reference[qid]
        old = base.loc[qid]
        context = {"archive":dict(answer=old.answer,evidence=old.evidence.split()),
                   **{a:p[a] for a in ("blind","annotated")}}
        for arm,pred in context.items():
            if arm!="archive":
                assert set(pred["evidence"])<=set(r[arm])
            val = score.score_item(item,pred)
            for label in ("all",r["stratum"],"same" if r["identical"] else "changed"):
                metrics[label][arm].append(val)
    output = {"rows":len(predictions),"slices":{}}
    for label,arms in metrics.items():
        output["slices"][label] = {arm:{"S":score.total(rows),"correct":sum(r["a"]>0 for r in rows),
                                         "invalid_or_skip":sum(not r["valid"] or r["answer"]=="skip" for r in rows)}
                                   for arm,rows in arms.items()}
    diffs = np.array([a["w"]*(a["s"]-b["s"]) for a,b in zip(metrics["all"]["annotated"],metrics["all"]["blind"])])
    weights = np.array([r["w"] for r in metrics["all"]["blind"]])
    sample = np.random.default_rng(SEED).integers(0,len(diffs),(2000,len(diffs)))
    output["annotated_minus_blind_raw_ci95"] = np.quantile(100*diffs[sample].sum(1)/weights[sample].sum(1),[.025,.975]).tolist()
    (OUT/"metrics.json").write_text(json.dumps(output,indent=2))
    print("NTO_CONTEXT_RESULT",json.dumps(output["slices"]["all"]),flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step",choices=("prepare","evaluate"))
    parser.add_argument("--port",type=int,default=18751)
    args = parser.parse_args()
    prepare() if args.step=="prepare" else evaluate(args.port)

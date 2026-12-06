"""Recover calendar policies on training stories, then check held stories."""
from collections import Counter, defaultdict
from datetime import date
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
import re
import sys
import numpy as np
import pandas as pd
from calendar_generator import elapsed

inputs = Path("/kaggle/input")
output = Path("/kaggle/working")
root = next(inputs.rglob("specialists-input.json")).parent / "reference/2b/overnight"
data = next(inputs.rglob("qwen-nf4")).parent / "data"
sys.path[:0] = [str(root), str(data)]
import score
import submission
from compact_pointer import events, operator
from focus_grounding import stems
from quantities import dates
from split_by_ids import reader_folds


def frame(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid")


def equal(a, b):
    return score.correct(score.norm(a, "number")[0], score.norm(b, "number")[0], "number")


def evaluate():
    train, test = [frame(data / f"{s}.csv") for s in ("train", "test")]
    questions = pd.concat([train, test])
    base = pd.concat([frame(next(inputs.rglob(f"yesno-routed-merged{s}.csv")))
                      for s in ("-oof", "")]).loc[questions.index]
    groups = frame(data / "train_groups.csv").loc[train.index, "group"]
    folds = reader_folds(train, groups, next(inputs.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)), np.arange(len(train), len(questions))))
    posts = pd.read_parquet(data / "corpus.parquet", columns=["post_id", "date", "text"]).set_index("post_id")
    banks = [json.loads((root / "checks" / f"{k}-search-lists.json").read_text()) for k in ("planned", "passage")]
    gold = {item["id"]: item for item in score.load_gold([str(data / "train.csv")])}
    @lru_cache(maxsize=18000)
    def article(pid):
        raw = posts.at[pid, "text"].lower().replace("ё", "е")
        pub = date.fromisoformat(str(posts.at[pid, "date"]))
        facts = []
        for day, pos, kind in dates(raw, pub):
            if kind in (1, 2, 3):
                facts.append((day, stems(raw[max(pos-100, 0):pos+115])))
        return pub, stems(raw), facts

    def sources(row, pids, phrases):
        asked = date.fromisoformat(row.asked_at)
        bundles = []
        for role in phrases:
            words = stems(role)
            documents, mentions = [], []
            for rank, pid in enumerate(pids):
                pub, text, facts = article(pid)
                assert pub <= asked
                fit = len(text & words) / max(1, len(words)) + .20 / (rank+1)
                documents.append((fit, pub, pid))
                for day, local in facts:
                    if day <= asked:
                        mentions.append((fit+.8*len(local&words)/max(1,len(words)),day,pid))
            bundles.append({"publication":sorted(documents, reverse=True)[:8],
                            "event":sorted(mentions, reverse=True)[:8]})
        return bundles

    def templates(row, pids):
        asked = date.fromisoformat(row.asked_at)
        unit = operator(row.unit)
        roles = events(row.question)
        start, end = sources(row,pids,roles)
        dates_in_query = [d for d,_,kind in dates(row.question.lower(),asked) if kind in (1,2,3) and d<=asked]
        asof = [(1.,asked,None)]
        explicit = [(1.,d,None) for d in dates_in_query]
        modes = ["full","inclusive"] if unit=="days" else ["full","boundary","average"]
        answers = {}
        for origin, endpoint, rule in product(("event","publication"),("event","publication","asof","explicit"),modes):
            last = asof if endpoint=="asof" else explicit if endpoint=="explicit" else end[endpoint]
            possible = {}
            for v,a,pa in start[origin]:
                for w,b,pb in last:
                    if a>=b:
                        continue
                    n=elapsed(a,b,unit,rule)
                    refs=tuple(dict.fromkeys(p for p in (pa,pb) if p is not None))
                    strength=v+w
                    if n not in possible or strength>possible[n][0]:
                        possible[n]=(strength,refs)
            name=(origin,endpoint,rule)
            answers[name]=sorted(((s,str(n),ids) for n,(s,ids) in possible.items()),reverse=True)
        return answers

    rows={}
    interval=re.compile(r"прош|отдел|между|после|перед|до |спустя|раньше|позже|длил|от |с момента|занял")
    for i,r in enumerate(questions.itertuples()):
        unit=operator(r.unit)
        if r.answer_format!="number" or not unit or not interval.search(r.question.lower()):
            continue
        key=r.Index
        old=list(map(int,base.at[key,"evidence"].split()))
        pids=list(dict.fromkeys(old+[p for b in banks for p in b[key]["rank"][:12]]))
        blind=templates(r,pids)
        if i<len(train):
            oracle=templates(r,gold[key]["_G"])
        else:
            oracle=None
        rows[i]=(unit,blind,oracle)
    result=base.copy()
    held_records=[]
    selection=[]
    for k,(fit,held) in enumerate(folds):
        for unit in ("days","months","years"):
            training=[i for i in fit if i in rows and rows[i][0]==unit]
            rules=rows[training[0]][1] if training else {}
            def correct(i,values):
                return bool(values) and equal(values[0][1],gold[questions.index[i]]["answer"])
            def best(view):
                return max(rules,key=lambda t:(
                    sum(correct(i,rows[i][view][t]) for i in training),t[2]=="full",t[1]=="publication"))
            fallback=("publication","publication","full")
            blind_policy=best(1) if training else fallback
            oracle_policy=best(2) if training else fallback
            gain=[]
            for i in training:
                c=rows[i][1][blind_policy]
                key=questions.index[i]
                if c and not equal(c[0][1],base.at[key,"answer"]):
                    g=gold[key]
                    v=score.score_item(g,dict(answer=c[0][1],evidence=c[0][2]))["s"]
                    old=score.score_item(g,dict(answer=base.at[key,"answer"],evidence=base.at[key,"evidence"].split()))["s"]
                    gain.append(v-old)
            allow=len(gain)>=8 and np.mean(gain)>.08
            selection.append(dict(fold=k,unit=unit,fit=len(training),blind=blind_policy,oracle=oracle_policy,allow=bool(allow)))
            for i in held:
                if i not in rows or rows[i][0]!=unit:continue
                key=questions.index[i]
                c=rows[i][1][blind_policy]
                if allow and c and not equal(c[0][1],base.at[key,"answer"]):
                    result.loc[key]=c[0][1]," ".join(map(str,c[0][2]))
                if k==4:continue
                o=rows[i][2][oracle_policy]
                target=gold[key]["answer"]
                any_oracle=any(equal(a,target) for opts in rows[i][2].values() for _,a,_ in opts)
                held_records.append(dict(qid=key,unit=unit,level=train.at[key,"level"],fold=k,
                    blind_attempt=bool(c),blind_hit=correct(i,c),oracle_attempt=bool(o),oracle_hit=correct(i,o),oracle_any=any_oracle,
                    change=base.at[key,"answer"]!=result.at[key,"answer"]))
    stats={}
    for bucket,items in [("all",held_records),*[(lv,[x for x in held_records if x["level"]==lv]) for lv in ("light","medium","heavy")]]:
        if not items:continue
        counts={t:sum(v[t] for v in items) for t in ("blind_attempt","blind_hit","oracle_attempt","oracle_hit","oracle_any","change")}
        stats[bucket]={"n":len(items),**counts,"blind_precision":counts["blind_hit"]/max(1,counts["blind_attempt"]),
                       "oracle_precision":counts["oracle_hit"]/max(1,counts["oracle_attempt"])}
    for name,p in (("base",base),("blind",result)):
        items=[score.score_item(g,dict(answer=p.at[key,"answer"],evidence=p.at[key,"evidence"].split())) for key,g in gold.items()]
        stats[name]=score.total(items)
    test_pred=result.loc[test.index]
    assert test_pred.index.equals(frame(data/"sample_submission.csv").index)
    assert not submission.validate_rows(test_pred.reset_index().to_dict("records"),test.reset_index().to_dict("records"),posts.index)
    assert all(str(posts.at[int(pid),"date"])<=test.at[key,"asked_at"] for key,ev in test_pred.evidence.items() for pid in ev.split())
    stats["test_changed"]=int((test_pred!=base.loc[test.index]).any(axis=1).sum())
    (output/"calendar-generator-metrics.json").write_text(json.dumps(stats,indent=2))
    (output/"calendar-generator-policies.json").write_text(json.dumps(selection,indent=2))
    pd.DataFrame(held_records).to_csv(output/"calendar-generator-held.csv",index=False)
    test_pred.to_csv(output/"calendar-generator-test.csv")
    print(stats,flush=True)
if __name__=="__main__":
    evaluate()

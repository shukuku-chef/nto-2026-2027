"""Fit a date reader that keeps publication and event dates separate."""

from collections import Counter
from datetime import date
import io
from itertools import zip_longest
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from isolated_reader_vote import FILES, INPUT, pairwise_ci, read


OUT = Path("/kaggle/working/isolated-date-roles")
WORD = re.compile(r"[а-яa-z0-9]{3,}", re.I)
REPORT = re.compile(r"сообщ|рассказ|опубликов|публик|писал|написал|стало известно")
FIRST = re.compile(r"впервые|перв\w*\s+(?:сообщ|новост|публик)")
LAST = re.compile(r"в последний раз|последн")
PLAN = re.compile(r"планир|намеч|ожида|назнач|состоится|откроется|должн|пройдет|стартует")
ACTIVE = re.compile(r"прошел|открыли|состоял|стартовал|запустили|завершили|ввели")
CHANGE = re.compile(r"отменен|отменил|отлож|перенес|не состоится")
WORDS_MONTH = r"января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря"
NUMERIC_DAY = re.compile(rf"\b\d{{1,2}}\s+(?:{WORDS_MONTH})\b")


def terms(text):
    return {word[:5] for word in WORD.findall(text.lower().replace("ё","е"))} - {"когда","каког","число","числа","датат"}


def nearest(x, k):
    ids = np.argpartition(-x, k - 1)[:k]
    return ids[np.lexsort((ids, -x[ids]))]


def rank_inputs(public, current, data, posts):
    from isolated_temporal_retrieval import lexical_scores

    frozen = np.load(next(INPUT.rglob("archive-vectors.npy")), mmap_mode="r")
    all_questions = pd.read_csv(data / "train.csv", usecols=["qid"], dtype=str).qid.tolist()
    locator = {key:i for i,key in enumerate(all_questions)}
    assert len(frozen) == len(posts) + len(locator)
    date_stamps = pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
    dense = frozen[len(locator):]
    lexical, query = lexical_scores(posts.text.to_numpy(), public.question)
    source_ids = posts.index.to_numpy()
    alternate = {}
    with threadpool_limits(limits=3):
        for offset in range(0,len(public),12):
            batch = public.iloc[offset:offset+12]
            head = frozen[[locator[q] for q in batch.index]] @ dense.T
            for idx, (key,row) in enumerate(batch.iterrows()):
                eligible = date_stamps <= np.datetime64(row.asked_at)
                e5 = head[idx]
                bm25 = np.asarray(lexical[:,query[offset+idx].indices].sum(axis=1)).ravel()
                e5[~eligible] = -np.inf
                bm25[~eligible] = -np.inf
                a,b = nearest(e5,28), nearest(bm25,28)
                ordered = [int(source_ids[p]) for block in zip(a,b) for p in block if eligible[p]]
                alternate[key] = list(dict.fromkeys([*current[key][:8], *ordered, *current[key]]))[:32]
    return alternate


def date_candidates(row, sources, floor, supports, posts, times, dates, written_dates, phase_features):
    question = row.question.lower().replace("ё","е")
    asked = date.fromisoformat(row.asked_at)
    domain = terms(question)
    planned = bool(PLAN.search(question))
    first = bool(FIRST.search(question))
    report = bool(REPORT.search(question))
    prior = floor["answer"]
    reader_count = Counter(a for a, _ in supports)
    source_by_answer = {}
    for candidate, citations in supports:
        for p in citations:
            if times[p] <= asked:
                source_by_answer.setdefault(candidate, Counter())[p] += 1
    traces = {}
    for rank,pid in enumerate(sources):
        published = times[pid]
        text = posts[pid].lower().replace("ё","е")
        words = terms(text[:1600])
        options = [(d,pos,kind) for d,pos,kind in dates(text,published)
                   if kind <= 3 or (kind in (4,5) and report is False)]
        if phase_features:
            options += [(d,pos,6) for d,pos,_ in written_dates(text,published)]
        for value,pos,kind in sorted(set(options)):
            snippet = text[max(0,pos-85):pos+85] if kind else text[:180]
            local = terms(snippet)
            forward = value > asked
            plan = bool(PLAN.search(snippet))
            if forward and (not phase_features or (value-asked).days > 365 or not plan):
                continue
            year_explicit = str(value.year) in snippet
            a = value.isoformat()
            whole = len(domain & words) / max(1,len(domain))
            match = len(domain & local) / max(1,len(domain))
            basic = [whole, match, 1/(rank+1), kind == 0, math.log1p((asked-published).days),
                     math.log1p(abs((value-published).days)), pos/ max(1,len(text))]
            extra = [report, first, planned, forward, report and kind == 0, planned and plan,
                     first and kind == 0, bool(CHANGE.search(snippet)), bool(ACTIVE.search(snippet)),
                     year_explicit, bool(NUMERIC_DAY.search(snippet)), kind == 6, bool(LAST.search(question))]
            priority = .40*whole + .45*match + .15/(rank+1)
            traces.setdefault(a,[]).append((priority,pid,basic,extra))
    bank = []
    for answer in dict.fromkeys([*traces,*reader_count]):
        if answer != "no_info" and not re.fullmatch(r"\d{4}-\d{2}-\d{2}",answer):
            continue
        explanations = sorted(traces.get(answer,[]),key=lambda x:(-x[0],x[1]))
        best = explanations[0] if explanations else (0.,0,[0]*7,[0]*13)
        voted = source_by_answer.get(answer, Counter()).most_common()
        evidence = list(dict.fromkeys([*(p for p,_ in voted),*(r[1] for r in explanations)]))[:5]
        if answer == "no_info":
            evidence=[]
        context = [reader_count[answer], answer == prior, answer == "no_info", len({x[1] for x in explanations}), *best[2]]
        bank.append((dict(answer=answer,evidence=evidence), context + (best[3] if phase_features else [])))
    return bank


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    sys.path[:0] = [str(data),str(next(INPUT.rglob("quantities.py")).parent)]
    import score
    import submission
    from quantities import dates
    from word_date_mentions import written_dates

    with zipfile.ZipFile(next(INPUT.rglob("isolated-readers.zip"))) as bundle:
        train_bytes,held_bytes = [bundle.read("reference/2b/data/"+p) for p in ("train.csv","test.csv")]
        train,held=[read(io.BytesIO(raw)) for raw in (train_bytes,held_bytes)]
        outputs={suffix:[read(io.BytesIO(bundle.read(name.removesuffix(".csv")+suffix+".csv")))
                         for name,_ in FILES] for suffix in ("-oof","")}
    groups=read(data/"train_groups.csv")["group"]
    assert len(train)==600 and len(held)==200 and "answer" not in held.columns
    assert set(groups.loc[train.index]).isdisjoint(groups.loc[held.index])
    assert all(set(table.index)==set(frame.index)
               for frame,part in ((train,"-oof"),(held,"")) for table in outputs[part])
    (OUT/"held-questions.csv").write_bytes(held_bytes)
    with TemporaryDirectory() as temp:
        path=Path(temp)/"train.csv"
        path.write_bytes(train_bytes)
        fit={r["id"]:r for r in score.load_gold([str(path)])}
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    times={p:date.fromisoformat(str(d)) for p,d in posts.date.items()}
    bodies=posts.text.to_dict()
    shadow=read(next(INPUT.rglob("shadow-trained.csv"))).loc[held.index]
    fit_origin=outputs["-oof"][next(i for i,(name,_) in enumerate(FILES) if name.endswith("/grounded-support.csv"))]
    public=pd.concat([train[train.answer_format=="date"],held[held.answer_format=="date"]])
    base,support,current={}, {}, {}
    for key,row in public.iterrows():
        archived=key in fit
        floor=fit_origin.loc[key] if archived else shadow.loc[key]
        table=outputs["-oof" if archived else ""]
        observed=[(r.at[key,"answer"],[int(p) for p in r.at[key,"evidence"].split()]) for r in table]
        root=[int(p) for p in floor["evidence"].split()]
        union=dict.fromkeys([*root,*(p for block in zip_longest(*(p for _,p in observed)) for p in block if p is not None)])
        support[key],base[key]=observed,floor
        current[key]=[p for p in union if times[p]<=date.fromisoformat(row.asked_at)][:32]
    broad=rank_inputs(public,current,data,posts)
    print("Date questions",len(public),flush=True)

    predictions,banks={},{}
    for method,sources,roles in (("current",current,False),("current-roles",current,True),("broad-roles",broad,True)):
        bank={key:date_candidates(row,sources[key],base[key],support[key],bodies,times,dates,written_dates,roles)
              for key,row in public.iterrows()}
        banks[method]=bank
        x,y,w=[],[],[]
        for key in train.index.intersection(bank):
            labels=bank[key]
            if not labels:
                continue
            x.extend(f for _,f in labels)
            y.extend(score.score_item(fit[key],p)["s"] for p,_ in labels)
            w.extend([fit[key]["_w"]/len(labels)]*len(labels))
        model=HistGradientBoostingRegressor(max_iter=100,max_leaf_nodes=9,learning_rate=.055,
                                             min_samples_leaf=30,l2_regularization=1.5,random_state=42)
        direct,guarded=shadow.copy(),shadow.copy()
        with threadpool_limits(limits=2):
            model.fit(x,y,sample_weight=np.asarray(w)/np.mean(w))
            for key in held.index.intersection(bank):
                labels=bank[key]
                if not labels:
                    continue
                prob=model.predict([f for _,f in labels])
                best=int(prob.argmax())
                pick=labels[best][0]
                row=(pick["answer"]," ".join(map(str,pick["evidence"])))
                direct.loc[key]=row
                if prob[best]>=.72:
                    guarded.loc[key]=row
        predictions[f"{method}-direct"],predictions[f"{method}-guarded"]=direct,guarded
    gold={r["id"]:r for r in score.load_gold([str(data/"train.csv")]) if r["id"] in held.index}
    coverage={method:sum(any(score.score_item(gold[key], p)["a"]>0 for p,_ in bank[key])
                         for key in held.index.intersection(bank)) for method,bank in banks.items()}
    def evaluate(table):
        return {key:score.score_item(g,dict(answer=table.at[key,"answer"],evidence=table.at[key,"evidence"].split()))
                for key,g in gold.items()}
    origin=evaluate(shadow)
    metrics=dict(coverage=coverage,baseline=score.total(list(origin.values())),variants={})
    for name,table in predictions.items():
        path=OUT/f"{name}.csv"
        table.to_csv(path)
        assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
            submission.read_csv(OUT/"held-questions.csv",["qid","answer_format"]),set(bodies))
        assert all(times[int(p)]<=date.fromisoformat(held.at[key,"asked_at"])
                   for key,row in table.iterrows() for p in row.evidence.split())
        graded=evaluate(table)
        values=[r for key,r in graded.items() if gold[key]["answer_format"]=="date"]
        metrics["variants"][name]=dict(S=score.total(list(graded.values())),dates=score.total(values),
            correct=sum(r["a"]>0 for r in values),changes=int((table!=shadow).any(axis=1).sum()),
            ci=pairwise_ci(origin,graded,groups))
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(metrics,flush=True)


if __name__=="__main__":
    run()

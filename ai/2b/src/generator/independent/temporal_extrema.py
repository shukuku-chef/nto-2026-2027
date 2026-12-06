"""Find the earliest or latest closely matching dated source in the archive."""
from collections import defaultdict
from datetime import date
from hashlib import file_digest
import itertools
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

CONTENT=Path("/content")
ASSETS=CONTENT/"nto-fourth-linear/assets/reference/2b/overnight"
DATA=ASSETS/"data"
OUTPUT=CONTENT/"temporal-extrema"
sys.path[:0]=[str(CONTENT/"pool-latent"),str(CONTENT/"nto-frontier"),str(DATA),str(ASSETS)]
import score
import submission
from quantities import dates as date_mentions
from split_by_ids import reader_folds

FIRST=re.compile(r"впервые|первое упомин|первый раз|перв[аоеую]+ публикац|перв[ыоеую]+ сообщ",re.I)
LAST=re.compile(r"последний раз|последнее сообщ|последн[юяуюе]+ публикац",re.I)
REPORT=re.compile(r"опубликов|публикац|упомин|писа|сообщ|рассказ|в новост",re.I)
QUESTION_WORD=re.compile(r"какого числа|на какой день|в какую дату|в какой день|когда|какая дата|до даты вопроса",re.I)
STEMS=re.compile(r"[а-яa-z0-9]{3,}",re.I)
SENTENCES=re.compile(r"(?<=[.!?])\s+|\n+")
WIDTHS=(.032,.065,.105,.148)
WAYS=tuple(itertools.product(WIDTHS,("published","stated")))


def tokens(s):
    return [word[:6] for word in STEMS.findall(s.lower().replace("ё","е"))]


def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def top(scores,ix,n):
    if len(ix)>n:
        ix=ix[np.argpartition(-scores[ix],n-1)[:n]]
    return ix[np.lexsort((ix,-scores[ix]))]


def run():
    OUTPUT.mkdir(exist_ok=True,parents=True)
    train,test=[read(DATA/f"{p}.csv") for p in ("train","test")]
    questions=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    q=list(questions.itertuples())
    groups=read(DATA/"train_groups.csv").group.loc[train.index]
    inc=pd.concat([read(CONTENT/"pool-followup-results"/f"pool-followup{s}.csv") for s in ("-oof","")])
    data=pd.read_parquet(DATA/"corpus.parquet",columns=["post_id","date","text"])
    pid=data.post_id.to_numpy()
    stamps=pd.to_datetime(data.date).to_numpy(dtype="datetime64[D]")
    dates=np.asarray([date.fromisoformat(str(v)) for v in data.date])
    asked=pd.to_datetime(questions.asked_at).to_numpy(dtype="datetime64[D]")
    col={p:i for i,p in enumerate(pid)}
    indexes=np.load(CONTENT/"e5-vectors.npy",mmap_mode="r")
    assert len(indexes)==len(q)+len(data)
    vector=indexes[len(q):]
    fit=TfidfVectorizer(analyzer=tokens,sublinear_tf=True,min_df=3,dtype=np.float32,max_features=145000)
    lexical_doc=fit.fit_transform(data.text)
    words_by_term={t:float(fit.idf_[i]) for t,i in fit.vocabulary_.items()}
    possibles={}
    for i,r in enumerate(q):
        if r.answer_format!="date":
            continue
        first=FIRST.search(r.question)
        last=LAST.search(r.question)
        if bool(first)==bool(last):
            continue
        clean=QUESTION_WORD.sub(" ",FIRST.sub(" ",LAST.sub(" ",REPORT.sub(" ",r.question))))
        query=set(tokens(clean))
        if not query:
            continue
        eligible=np.flatnonzero(stamps<=asked[i])
        lex=(lexical_doc@fit.transform([clean]).T).toarray().ravel()
        semantic=vector@indexes[i]
        high=top(.58*semantic+.42*lex,eligible,6)
        anchor=np.average(vector[high[:4]],axis=0,weights=[4.,3.,2.,1.])
        anchor/=max(.001,np.linalg.norm(anchor))
        dense=vector@anchor
        merged=.48*semantic+.34*lex+.18*dense
        close=top(merged,eligible,90)
        firstpass=top(lex,eligible,45)
        day0=stamps[close[0]]
        distant=eligible[stamps[eligible]<day0] if first else eligible[stamps[eligible]>day0]
        spaced=top(.58*lex+.42*semantic,distant,40)
        options=list(dict.fromkeys([*close,*firstpass,*spaced]))
        rare=set(sorted(query,key=lambda w:-words_by_term.get(w,0.))[:8])
        denom=max(1.,sum(words_by_term.get(w,0.) for w in rare))
        evidence=[]
        for j in options:
            body=data.text.iat[j]
            sentences=[s for s in SENTENCES.split(body) if s.strip()]
            context=max(sentences,key=lambda s:len(rare&set(tokens(s)))/(1+len(s)/330),default="")
            coverage=sum(words_by_term.get(w,0.) for w in rare&set(tokens(context)))/denom
            if coverage<.10 and lex[j]<.11:
                continue
            strength=float(merged[j]+.105*coverage)
            evidence.append((j,strength,context))
        if not evidence:
            continue
        peak=max(strength for _,strength,_ in evidence)
        dates_seen={}
        for width,mode in WAYS:
            pool=[]
            for j,strength,context in evidence:
                if strength<peak-width:
                    continue
                if mode=="published":
                    found=[dates[j]]
                else:
                    found=[d for d,_,kind in date_mentions(context.lower().replace("ё","е"),dates[j])
                           if kind in (1,2,3) and np.datetime64(d,"D")<=asked[i]]
                pool.extend((d,int(pid[j]),float(strength)) for d in found)
            if not pool:
                dates_seen[(width,mode)]=None
                continue
            edge=(min if first else max)(v[0] for v in pool)
            supports=sorted((item for item in pool if item[0]==edge),key=lambda p:-p[2])
            ids=list(dict.fromkeys(p for _,p,_ in supports))[:5]
            dates_seen[(width,mode)]=(str(edge),ids)
        genre=("first" if first else "last","report" if REPORT.search(r.question) else "fact")
        possibles[i]=(genre,dates_seen)

    path=OUTPUT/"candidates.json"
    serial={questions.index[i]:{f"{mode}-{width}":v for (width,mode),v in seen.items()}
            for i,(_,seen) in possibles.items()}
    path.write_text(json.dumps(serial,sort_keys=True))
    with path.open("rb") as stream:
        sha=file_digest(stream,"sha256").hexdigest()
    gold={g["id"]:g for g in score.load_gold([str(DATA/"train.csv")])}
    def baseline(i):
        k=questions.index[i]
        return score.score_item(gold[k],dict(answer=inc.at[k,"answer"],evidence=inc.at[k,"evidence"].split()))
    def measure(i,p):
        k=questions.index[i]
        return score.score_item(gold[k],dict(answer=p[0],evidence=p[1]))

    groups_seen={i for i in possibles if i<len(train)}
    weighted_oracle=sum(max([baseline(i)["s"],*[measure(i,v)["s"] for v in possibles[i][1].values() if v is not None]])
                            *gold[questions.index[i]]["_w"] for i in groups_seen)
    total=sum(gold[questions.index[i]]["_w"] for i in groups_seen)
    oracle=100*weighted_oracle/total if total else 0.
    base_scope=score.total([baseline(i) for i in sorted(groups_seen)])
    result=inc.copy()
    decisions=[]
    kinds=sorted({k for k,_ in possibles.values()})
    folds=reader_folds(train,groups,ASSETS/"kaggle/four-output")
    folds.append((np.arange(len(train)),np.arange(len(train),len(questions))))
    for outer,(fit_index,held) in enumerate(folds):
        chosen={}
        for genre in kinds:
            matched=[i for i in fit_index if i in possibles and possibles[i][0]==genre]
            if len(matched)<8 or groups.iloc[matched].nunique()<4:
                continue
            gains=np.zeros((3,len(WAYS)))
            for j,(_,ids) in enumerate(GroupKFold(3).split(matched,groups=groups.iloc[matched])):
                for offset in ids:
                    i=matched[offset]
                    before=baseline(i)
                    variants=possibles[i][1]
                    for w,way in enumerate(WAYS):
                        item=variants[way]
                        if item:
                            gains[j,w]+=(measure(i,item)["s"]-before["s"])*before["w"]
            reliable=[j for j in range(len(WAYS)) if (gains[:,j]>0).sum()>=2 and gains[:,j].sum()>0]
            if reliable:
                chosen[genre]=WAYS[max(reliable,key=lambda j:gains[:,j].sum())]
        for i in held:
            if i not in possibles:
                continue
            genre,choices=possibles[i]
            key=questions.index[i]
            option=choices.get(chosen.get(genre))
            if option:
                result.loc[key]=[option[0]," ".join(map(str,option[1]))]
        decisions.append({"/".join(g):v for g,v in chosen.items()})

    out=[]
    base=[]
    for i,k in enumerate(train.index):
        base.append(baseline(i))
        out.append(measure(i,(result.at[k,"answer"],result.at[k,"evidence"].split())))
    block=pd.DataFrame([[a["w"],a["w"]*(b["s"]-a["s"])] for a,b in zip(base,out)],index=groups.to_numpy())
    cluster=block.groupby(level=0).sum().to_numpy()
    boot=cluster[np.random.default_rng(42).integers(len(cluster),size=(4000,len(cluster)))].sum(1)
    report={"scope_train":len(groups_seen),"scope_test":len(possibles)-len(groups_seen),
            "base_scope":base_scope,"oracle_scope":oracle,"sha256":sha,
            "base":score.total(base),"merged":score.total(out),"choices":decisions,
            "paired_ci":(100*np.quantile(boot[:,1]/boot[:,0],[.025,.975])).tolist()}
    for part,frame in [("train",train),("test",test)]:
        path=OUTPUT/f"extrema-{part}.csv"
        pred=result.loc[frame.index]
        pred.to_csv(path)
        assert all(stamps[col[int(p)]]<=np.datetime64(frame.at[k,"asked_at"],"D")
                   for k,row in pred.iterrows() for p in row.evidence.split())
        assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
              submission.read_csv(DATA/f"{part}.csv",["qid","answer_format"]),set(pid))
        if part=="test":
            assert pred.index.equals(read(DATA/"sample_submission.csv").index)
        with path.open("rb") as stream:
            report[part]={"changes":int(pred.ne(inc.loc[frame.index]).any(axis=1).sum()),
                          "sha256":file_digest(stream,"sha256").hexdigest()}
    (OUTPUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_EXTREMA",json.dumps(report),flush=True)


if __name__=="__main__":
    with threadpool_limits(1):
        run()

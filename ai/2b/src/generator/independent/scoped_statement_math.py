"""Read arithmetic that is explicit in the structure of a publication."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import pandas as pd


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/scoped-statement-math")
PARTS = re.compile(r"(?<=[.!?;])\s+|\n+")
WORD = re.compile(r"[а-яa-z]{4,}")
STOP = set("сколь рублей рубля сумма какой месяц челов стоит прошл числа всего дешев подор вырас вырос первом будет".split())
INTEGER = r"(?:\d{1,3}(?:[ \xa0]\d{3})+|\d+)"
MEDAL_COUNT = re.compile(r"(?<![\d.,])(\d{1,2})\s*(золот\w*|серебр\w*|бронзов\w*)")
SUMMARY = re.compile(r"\b(?:итого|всего|завоевал\w*|выиграл\w*|забрал\w*)\b")
COUNT_TOTAL = re.compile(
    rf"\b(?:точное|общее)\s+(?:число|количество)\s+(?:[а-я]+\s+){{0,3}}(?:[-—–:]\s*)?({INTEGER})"
)
HOLIDAY_COUNT = re.compile(
    rf"(?:в\s+период|за|во\s+время)\s+(?:новогодн\w*\s+)?(?:каникул\w*|праздник\w*)"
    rf"(?:\s+[а-я]+){{0,5}}\s+({INTEGER})"
)
YEAR_START = re.compile(r"\bс\s+начала\s+(?:текущего\s+года|года|20\d\d\s+года)\b")
MONTH = re.compile(r"тридцат\w*\s+дн\w*|\b30\s+дн\w*|\b(?:на|за)\s+(?:один\s+)?месяц\b|\bмесячн\w*\b")
MONTHLY_FARE = re.compile(r"абонемент\w*|пропуск\w*|тариф\w*|плат\w*")
PRICE_CHANGE = re.compile(rf"\bс\s+({INTEGER})\s*(?:руб\w*|₽)?\s+до\s+({INTEGER})\s*(?:руб\w*|₽)")
PRICE_INCREASE = re.compile(r"вырос|выраст|подорож|повыс|увелич")


def normalize(text):
    return text.lower().replace("ё","е")


def words(text):
    return {w[:5] for w in WORD.findall(text)} - STOP


def integer(raw):
    return int("".join(raw.split()))


def mode(row):
    q=normalize(row.question)
    if "руб" in row.unit and MONTH.search(q) and MONTHLY_FARE.search(q) and PRICE_INCREASE.search(q):
        return "monthly_rate"
    if (re.search(r"медал|наград",q) and
            re.search(r"перв\w*\s+и\s+втор|золот\w*\s+и\s+серебр",q)):
        return "medals"
    if re.search(r"вычесть.+\bиз\s+общ",q) and re.search(r"празднич|каникул",q) and YEAR_START.search(q):
        return "holiday_subset"


def extract(article,kind):
    sentences=[s for s in PARTS.split(article) if s.strip()]
    for i,line in enumerate(sentences):
        if kind=="medals" and SUMMARY.search(line):
            amounts={word[:4]:int(n) for n,word in MEDAL_COUNT.findall(line)}
            if "золо" in amounts and "сере" in amounts:
                yield amounts["золо"]+amounts["сере"]
        elif kind=="monthly_rate" and MONTH.search(line) and MONTHLY_FARE.search(line):
            for first,last in PRICE_CHANGE.findall(line):
                if integer(last)>integer(first):
                    yield integer(last)-integer(first)
        elif kind=="holiday_subset":
            span=" ".join(sentences[max(0,i-1):i+2])
            total=COUNT_TOTAL.search(line)
            partial=HOLIDAY_COUNT.search(span)
            if total and partial and YEAR_START.search(span):
                a,b=integer(total[1]),integer(partial[1])
                if a>b:
                    yield a-b


def read(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid",verify_integrity=True)


def ranks(folder, digest_key):
    source=next(p for p in INPUT.rglob("ranks.json") if p.parent.name==folder)
    raw=source.read_bytes()
    assert sha256(raw).hexdigest()==json.loads(source.with_name("metrics.json").read_bytes())[digest_key]
    return json.loads(raw)


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    sys.path.insert(0,str(data))
    import score,submission

    dense=ranks("contrastive-retrieval","sha256")
    background=ranks("local-window-retrieval","ranks_sha256")
    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    q=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    base=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    days=posts.date.astype(str).str[:10].to_dict()
    fields=("dense","adapted","background")
    arms={f:base.copy() for f in (*fields,"agreed")}
    outcomes={}
    scope=Counter()
    for row in q.itertuples():
        if row.answer_format!="number" or not (kind:=mode(row)):
            continue
        k=row.Index
        scope[("train" if k in train.index else "test",kind)]+=1
        named=set(words(normalize(row.question)))
        views={"dense":dense[k]["dense"],"adapted":dense[k]["adapted"],"background":background[k]["background"]}
        options={}
        for name,ids in views.items():
            hits=[]
            for i,pid in enumerate(ids[:24]):
                assert days[pid]<=row.asked_at
                article=normalize(posts.at[pid,"text"])
                relevance=len(named&words(article))
                if relevance<2:
                    continue
                for value in dict.fromkeys(extract(article,kind)):
                    quality=relevance/max(1,len(named))+.35/(i+1)
                    hits.append((str(value),int(pid),quality))
            options[name]=sorted(hits,key=lambda x:(-x[2],x[1]))
        supportive=[options[v][0] for v in ("adapted","background") if options[v]]
        options["agreed"]=[max(supportive,key=lambda x:x[2])] if len(supportive)==2 and supportive[0][0]==supportive[1][0] else []
        outcomes[k]=dict(kind=kind,options=options)
        for name,values in options.items():
            if values:
                answer,pid,_=values[0]
                refs=list(dict.fromkeys([str(pid),*base.at[k,"evidence"].split()]))[:5]
                arms[name].loc[k]=answer," ".join(refs)
    raw=json.dumps(outcomes,sort_keys=True).encode()
    (OUT/"candidates.json").write_bytes(raw)
    gold={g["id"]:g for g in score.load_gold([str(data/"train.csv")])}
    report={"scope":{f"{part}/{kind}":count for (part,kind),count in scope.items()},
            "candidates_sha256":sha256(raw).hexdigest(),"arms":{}}
    for name,frame in {"archive":base,**arms}.items():
        files={}
        for part,questions in (("train",train),("test",test)):
            sub=frame.loc[questions.index]
            path=OUT/f"{name}-{part}.csv"
            sub.to_csv(path)
            assert all(days[int(p)]<=questions.at[k,"asked_at"] for k,ev in sub.evidence.items() for p in ev.split())
            assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            if part=="test":
                assert sub.index.equals(read(data/"sample_submission.csv").index)
            files[part]=dict(changes=int(sub.ne(base.loc[questions.index]).any(axis=1).sum()),
                             sha256=sha256(path.read_bytes()).hexdigest())
        scores=[score.score_item(g,dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split()))
                for k,g in gold.items()]
        report["arms"][name]=dict(S=score.total(scores),files=files)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report,flush=True)


if __name__=="__main__":
    run()

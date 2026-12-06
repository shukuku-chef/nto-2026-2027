"""Check dated archive premises against a statement derived from each yes/no question."""
from collections import Counter, defaultdict
from datetime import date
from hashlib import file_digest,sha256
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


INPUT=Path("/kaggle/input")
OUT=Path("/kaggle/working")/"yesno-entailment"
MODEL_DIR=Path("/kaggle/temp")/"public-rumodernbert-nli"
REPO="Feudor2/rumodernbert-nli"
REVISION="2a56d4f23712d13945b4012bdc17dcf1c4aa63df"
FILE_HASHES={
    "config.json":"54762f8abcbc98ee77e4103c569bed860aaa3125f853ec7c16c26f9776f98421",
    "tokenizer.json":"996fa12f26e0e0874f8af6eee635885db2ee83caa7267e8c9853ac70e6af2b9c",
    "tokenizer_config.json":"8095dc39f74da63c5a2481e1b43bf1e873e4c8de423ebd41666ec3d913bf7902",
    "model.safetensors":"0d4f5af9d4aaa1919f1ebfa2df0d7c1803064535e5e3802843bce5de35489ad9",
}
SEED=4167
PREFIX=re.compile(r"^(?:верно|правда|точно|известно|подтверждено)\s+ли\s*(?:[,.:]\s*)?(?:что\s+)?",re.I)
POLAR=re.compile(r"\s+ли\b",re.I)
PLAN=re.compile(r"планиру|намеч|ожида|должн|обещ|состоится|откроется|будет")
DONE=re.compile(r"состоял|прош[её]л|открыли|запусти|заверш|заработал|ввели")
NEGATION=re.compile(r"\bне\b|\bни\b|отмен|отказ|перенес|отлож")
WORD=re.compile(r"[а-яa-z0-9]{3,}")
SENTENCES=re.compile(r"(?<=[.!?])\s+|\n+")
LABELS=("yes","no","promised","no_info")


def read(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def terms(text):
    return {w[:6] for w in WORD.findall(text.lower().replace("ё","е"))}


def assertion(question):
    text=question.strip().rstrip("? .")
    text=PREFIX.sub("",text)
    text=POLAR.sub("",text,count=1)
    return text[:1].upper()+text[1:]+"."


def focused(text,question):
    lines=[x.strip() for x in SENTENCES.split(text) if x.strip()]
    words=terms(question)
    best=sorted(range(len(lines)),key=lambda i:(-len(words&terms(lines[i])),i))[:2]
    return " ".join(lines[i][:235] for i in sorted(best))[:430]


def acquire():
    MODEL_DIR.mkdir(exist_ok=True,parents=True)
    for name,digest in FILE_HASHES.items():
        path=MODEL_DIR/name
        temp=path.with_suffix(path.suffix+".part")
        if not path.exists():
            subprocess.run(["curl","-fLsS","--retry","3","--retry-delay","3","--connect-timeout","20",
                  "--max-time","450","--continue-at","-","-o",str(temp),
                  f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"],check=True)
            temp.replace(path)
        with path.open("rb") as f:
            assert file_digest(f,"sha256").hexdigest()==digest,name
    print("NTO_NLI_MODEL",REVISION,flush=True)


def infer(pairs):
    import torch
    from transformers import AutoModelForSequenceClassification,AutoTokenizer

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    acquire()
    tok=AutoTokenizer.from_pretrained(MODEL_DIR,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(MODEL_DIR,local_files_only=True,
                        attn_implementation="sdpa").eval()
    assert [str(model.config.id2label[i]).lower() for i in range(3)]==["entailment","contradiction","neutral"]
    array=[]
    for i in range(0,len(pairs),20):
        subset=pairs[i:i+20]
        coded=tok([p for p,h in subset],[h for p,h in subset],return_tensors="pt",padding=True,
                  truncation=True,max_length=148)
        with torch.inference_mode():
            distribution=model(**coded).logits.softmax(1).numpy()
        assert np.isfinite(distribution).all()
        array.extend(distribution)
        if i%400==0:
            print("NTO_NLI_PAIRS",i+len(subset),len(pairs),flush=True)
    return np.asarray(array)


def profile(row,ranking,record,probs):
    v=np.asarray([record[p] for p in ranking],dtype=float)
    probabilities=probs[v[:,0].astype(int)]
    lexical=v[:,1]
    ages=v[:,2]
    cues=v[:,3:6]
    rank_bias=1/(1+np.arange(len(ranking)))
    evidence=probabilities[:,:2]*(.52+.48*lexical[:,None])
    mass=evidence*(.75+.25*rank_bias[:,None])
    entail,contradict=mass.T
    weights=.4+.6*np.exp(-ages/220)
    feature=[np.max(probabilities[:,2]),np.mean(probabilities[:,2]),np.min(probabilities[:,2]),
             *np.max(mass,axis=0),*np.mean(mass,axis=0),*np.max(mass[:3],axis=0),
             *np.mean(mass[:3],axis=0),*np.max(mass*weights[:,None],axis=0),
             np.max(entail)-np.max(contradict),*np.sum(mass>.42,axis=0),
             *np.max(cues*lexical[:,None],axis=0),*np.max(cues*mass[:,0:1],axis=0),
             *np.max(cues*mass[:,1:2],axis=0),np.max(lexical),np.mean(lexical),
             np.log1p(ages[np.argmax(entail)]),np.log1p(ages[np.argmax(contradict)]),
             bool(NEGATION.search(row.question.lower())),bool(PLAN.search(row.question.lower())),
             bool(DONE.search(row.question.lower())),len(terms(row.question))]
    planned=lexical*cues[:,0]*(.4+.6*probabilities[:,2])
    cite={answer:[ranking[i] for i in np.argsort(-values,kind="stable")[:5]]
          for answer,values in (("yes",entail),("no",contradict),("promised",planned))}
    cite["no_info"]=[]
    return np.asarray(feature),cite


def fit_model(keys,views,labels):
    X=np.asarray([views[k][0] for k in keys])
    y=[labels[k]["answer"] for k in keys]
    w=np.asarray([np.sqrt(labels[k]["_w"]) for k in keys])
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.55,max_iter=400,random_state=SEED))
    return model.fit(X,y,logisticregression__sample_weight=w)


def predict(k,views,model,before):
    features,evidence=views[k]
    distribution=model.predict_proba(features[None,:])[0]
    i=int(np.argmax(distribution))
    answer=model.classes_[i]
    ids=evidence[answer]
    old=[p for p,a in zip(distribution,model.classes_) if a==before]
    other=np.partition(distribution,-2)[-2]
    return dict(answer=answer,evidence=ids),float(distribution[i]-other),float(distribution[i]-(old[0] if old else 0.))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    new_path=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    expected=json.loads(new_path.with_name("metrics.json").read_text())["sha256"]
    assert sha256(new_path.read_bytes()).hexdigest()==expected
    new=json.loads(new_path.read_text())
    raw=json.loads((story/"independent-story-ranks.json").read_text())
    sys.path[:0]=[str(data),str(next(INPUT.rglob("split_by_ids.py")).parent)]
    import score
    import submission
    from split_by_ids import reader_folds
    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    qs=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    base=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    groups=read(data/"train_groups.csv").group.loc[train.index]
    labels={i["id"]:i for i in score.load_gold([str(data/"train.csv")])}
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    dates={p:date.fromisoformat(str(d)) for p,d in posts.date.items()}
    assert set(qs.index)==set(raw)==set(new)==set(base.index)
    pairs=[]
    rows={}
    for row in qs.itertuples():
        if row.answer_format!="yesno":
            continue
        k=row.Index
        cutoff=date.fromisoformat(row.asked_at)
        hypothesis=assertion(row.question)
        termset=terms(hypothesis)
        original=raw[k]["raw"][:12]
        current=list(dict.fromkeys(p for pair in zip(raw[k]["expansion"],new[k]["adapted"]) for p in pair))[:12]
        if not original or not current:
            continue
        record={}
        for pid in dict.fromkeys([*original,*current]):
            publish=dates[pid]
            assert publish<=cutoff
            excerpt=focused(posts.at[pid,"text"],hypothesis)
            fragment=excerpt.lower().replace("ё","е")
            record[pid]=(len(pairs),len(termset&terms(excerpt))/max(1,len(termset)),(cutoff-publish).days,
                         bool(PLAN.search(fragment)),bool(DONE.search(fragment)),bool(NEGATION.search(fragment)))
            pairs.append((f"{publish}. {excerpt}",hypothesis))
        rows[k]=(row,original,current,record)
    probs=infer(pairs)
    local={"raw":{},"expanded":{}}
    frozen_score={}
    for k,(row,o,e,r) in rows.items():
        local["raw"][k]=profile(row,o,r,probs)
        local["expanded"][k]=profile(row,e,r,probs)
        frozen_score[k]={int(pid):probs[meta[0]].tolist() for pid,meta in r.items()}
    (OUT/"nli-scores.json").write_text(json.dumps(frozen_score,sort_keys=True))
    print("NTO_NLI_ALL",len(rows),len(pairs),flush=True)
    before={k:score.score_item(item,dict(answer=base.at[k,"answer"],evidence=base.at[k,"evidence"].split())) for k,item in labels.items()}
    arms={s:base.copy() for s in ("raw","expanded","merged")}
    ready=[k for k in local["raw"] if k in labels and labels[k]["answer"] in LABELS]
    grid=((.15,.18),(.25,.25),(.40,.35),(.55,.45),(.68,.55))
    folds=reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(qs))))
    choices=[]
    for fold,(fit,held) in enumerate(folds):
        ids=train.index[fit].intersection(ready)
        trial=[]
        for a,b in GroupKFold(2).split(ids,groups=groups.loc[ids]):
            model=fit_model(ids[a],local["raw"],labels)
            gains=Counter()
            for k in ids[b]:
                candidate,lead,delta=predict(k,local["raw"],model,base.at[k,"answer"])
                gain=(score.score_item(labels[k],candidate)["s"]-before[k]["s"])*labels[k]["_w"]
                for t in grid:
                    if lead>=t[0] and delta>=t[1]:
                        gains[t]+=gain
            trial.append(gains)
        allowed=[t for t in grid if min(x[t] for x in trial)>0]
        margin=max(allowed,key=lambda t:sum(x[t] for x in trial)) if allowed else None
        choices.append(margin)
        model=fit_model(ids,local["raw"],labels)
        for k in qs.index[held].intersection(list(rows)):
            for name in ("raw","expanded"):
                pred,lead,delta=predict(k,local[name],model,base.at[k,"answer"])
                change=pred["answer"]," ".join(map(str,pred["evidence"]))
                arms[name].loc[k]=change
                if name=="expanded" and margin and lead>=margin[0] and delta>=margin[1]:
                    arms["merged"].loc[k]=change
        print("NTO_NLI_FOLD",fold,margin,flush=True)

    stats={"source_sha256":expected,"nli_revision":REVISION,"questions":len(rows),"pairs":len(pairs),"settings":choices,
           "baseline":{"all":score.total([before[k] for k in train.index]),
                       "yesno":score.total([before[k] for k in train.index if k in rows])},"arms":{}}
    for name,frame in arms.items():
        after=[score.score_item(labels[k],dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split())) for k in train.index]
        blocks=defaultdict(lambda:np.zeros(2))
        for a,b in zip((before[k] for k in train.index),after,strict=True):
            blocks[groups.at[a["qid"]]]+=a["w"]*np.array([b["s"]-a["s"],1.])
        blocks=np.array(list(blocks.values()))
        sample=blocks[np.random.default_rng(SEED).integers(0,len(blocks),(2500,len(blocks)))].sum(1)
        result={"S":score.total(after),"yesno":score.total([r for r in after if r["qid"] in rows]),
                "paired_ci":np.quantile(100*sample[:,0]/sample[:,1],[.025,.975]).tolist(),"files":{}}
        for part,subset in (("train",train),("test",test)):
            csv=OUT/f"{name}-{part}.csv"
            saved=frame.loc[subset.index]
            assert all(dates[int(p)]<=date.fromisoformat(subset.at[k,"asked_at"]) for k,r in saved.iterrows() for p in r.evidence.split())
            saved.to_csv(csv)
            errors=submission.validate_rows(submission.read_csv(csv,["qid","answer","evidence"],exact=True),
                        submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            assert not errors,errors[:5]
            if part=="test":
                assert saved.index.equals(read(data/"sample_submission.csv").index)
            result["files"][part]=dict(changes=int(saved.ne(base.loc[subset.index]).any(axis=1).sum()),sha256=sha256(csv.read_bytes()).hexdigest())
        stats["arms"][name]=result
    (OUT/"metrics.json").write_text(json.dumps(stats,indent=2))
    print("NTO_NLI_SCORE",{k:(v["yesno"],v["S"]) for k,v in stats["arms"].items()},flush=True)


if __name__=="__main__":
    with threadpool_limits(4):
        main()

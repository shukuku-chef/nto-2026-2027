"""Fit an order-balanced reader for two competing numeric answers."""
import argparse
from datetime import date,timedelta
from hashlib import file_digest
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

MODEL="Qwen/Qwen3-0.6B"
REVISION="c1899de289a04d12100db370d81485cdf75e47ca"
SEED=3905
TOKEN=re.compile(r"[а-яa-z0-9]{3,}",re.I)
SENTENCE=re.compile(r"(?<=[.!?])\s+|\n+")


def load(path):
    frame=pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def words(s):
    return {match[:6] for match in TOKEN.findall(s.lower().replace("ё","е"))}


def excerpt(text,query):
    parts=[s for s in SENTENCE.split(text) if s.strip()]
    return max(parts,key=lambda s:len(words(s)&query)/(1+len(s)/240),default="")[:180]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--assets",type=Path,required=True)
    parser.add_argument("--folds",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    sys.path.insert(0,str(args.data))
    import score

    train=load(args.data/"train.csv")
    questions=train.drop(columns=["answer","evidence"])
    groups=load(args.data/"train_groups.csv").group.loc[train.index]
    held=set(json.loads((args.folds/"four-ids-0.json").read_text()))
    held.update(json.loads((args.folds/"four-ids-2.json").read_text()))
    assert held.issubset(train.index) and len(held)==400
    fit=set(train.index)-held
    assert set(groups.loc[list(held)]).isdisjoint(groups.loc[list(fit)])
    gold={g["id"]:g for g in score.load_gold([str(args.data/"train.csv")])}
    old=load(args.assets/"pool-followup-oof.csv")
    alternatives=json.loads((args.assets/"independent-numeric-packs.json").read_text())["expansion"]
    posts=pd.read_parquet(args.data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    dates=posts.date.astype(str).to_dict()
    as_text=posts.text.to_dict()
    rng=np.random.default_rng(SEED)

    def equivalent(a,b,k):
        fmt=questions.at[k,"answer_format"]
        x,xv=score.norm(a,fmt)
        y,yv=score.norm(b,fmt)
        return xv and yv and score.correct(x,y,fmt)

    def official(k,answer,refs):
        return score.score_item(gold[k],{"answer":answer,"evidence":refs})

    def pair(k,part):
        if k not in alternatives:
            return
        r=questions.loc[k]
        options=list(alternatives[k].items())
        if part=="fit":
            # Use gold answers on the fitting side only. Reuse the same source
            # set in the wrong-answer example to isolate the value decision.
            a=gold[k]["answer"]
            ids=list(gold[k]["_G"])[:5]
            if not ids or a in score.SPECIAL:
                return
            if r.answer_format=="date":
                near=[dates[p] for p in ids]
                when=date.fromisoformat(a)
                near.extend(str(when+timedelta(days=d)) for d in (-1,3,-7,14))
            else:
                value=float(score.norm(a,"number")[0])
                near=[v.replace(",","." ) for p in ids
                      for v in re.findall(r"(?<!\d)\d+(?:[.,]\d+)?",as_text[p])]
                near=sorted(near,key=lambda v:abs(float(v)-value)/(1+abs(value)))[:12]
                near.extend(format(v,'.8g') for v in (value+1,value-1,2*value,value/2))
            wrong=list(dict.fromkeys(x for x in near if not equivalent(x,a,k)))
            if not wrong:
                return
            alternative=wrong[int(rng.integers(min(len(wrong),6)))]
            return {"qid":k,"a":a,"b":alternative,"sources_a":ids,"sources_b":ids,"part":part}
        a=old.at[k,"answer"]
        ids=list(map(int,old.at[k,"evidence"].split()))
        if not ids:
            return
        b=next(((x,d) for x,d in options if x not in score.SPECIAL and d["evidence"]
                and not equivalent(x,a,k)),None)
        if b is None:
            return
        return {"qid":k,"a":a,"b":b[0],"sources_a":ids,"sources_b":b[1]["evidence"],"part":part}

    collection=[]
    for part,ids,n in (("fit",fit,96),("held",held,48)):
        used=set()
        found=[]
        order=rng.permutation([k for k in questions.index if k in ids])
        for k in order:
            row=questions.loc[k]
            if row.answer_format not in ("number","date") or row.level=="light" or groups.at[k] in used:
                continue
            r=pair(k,part)
            if r is None:
                continue
            found.append(r)
            used.add(groups.at[k])
            if len(found)==n:
                break
        assert len(found)>=25
        collection.extend(found)
    path=args.out/"pairs.json"
    path.write_text(json.dumps(collection,sort_keys=True))
    with path.open("rb") as stream:
        fingerprint=file_digest(stream,"sha256").hexdigest()
    print("NTO_PROBE_PAIRS",int(sum(x["part"]=="fit" for x in collection)),
          int(sum(x["part"]=="held" for x in collection)),fingerprint,flush=True)

    def input_pair(row,reverse):
        k=row["qid"]
        question=questions.at[k,"question"]
        cutoff=questions.at[k,"asked_at"]
        unit=questions.at[k,"unit"]
        chosen=list(dict.fromkeys([*row["sources_a"][:2],*row["sources_b"][:2]]))
        assert all(dates[p]<=cutoff for p in chosen)
        context="\n".join(f"{i+1}. {dates[p]}: {excerpt(as_text[p],words(question))}" for i,p in enumerate(chosen))
        opts=[(row["a"],row["sources_a"]),(row["b"],row["sources_b"])]
        if reverse:
            opts.reverse()
        values=[]
        for label,(answer,refs) in zip("AB",opts):
            positions=" ".join(str(chosen.index(p)+1) for p in refs if p in chosen)
            values.append(f"{label}: {answer} ({positions})")
        return (f"{context}\nВопрос на {cutoff}: {question}\nЕдиница: {unit or 'без единицы'}. "
                f"Какой вариант следует из публикаций?\n"+ "\n".join(values)+"\nОтвет: ")

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.set_num_threads(3)
    weights=snapshot_download(MODEL,revision=REVISION,allow_patterns=["*.json","*.safetensors","merges.txt","vocab.json"])
    tokenizer=AutoTokenizer.from_pretrained(weights,local_files_only=True)
    tokenizer.truncation_side="left"
    model=AutoModelForCausalLM.from_pretrained(weights,local_files_only=True,dtype=torch.float32).eval()
    labels=[tokenizer.encode(c,add_special_tokens=False) for c in "AB"]
    assert all(len(t)==1 for t in labels)
    label_ids=torch.tensor([t[0] for t in labels])
    W=model.lm_head.weight[label_ids].detach()
    features=[]
    zero=[]
    with torch.inference_mode():
        for offset in range(0,len(collection),4):
            chunk=collection[offset:offset+4]
            batch=[input_pair(r,switch) for r in chunk for switch in (False,True)]
            encoded=tokenizer(batch,padding=True,truncation=True,max_length=256,return_tensors="pt")
            result=model.model(**encoded,use_cache=False).last_hidden_state
            end=encoded.attention_mask.sum(1)-1
            moments=result[torch.arange(len(batch)),end].float()
            preference=moments@W.T
            h=moments.numpy()
            d=preference[:,1]-preference[:,0]
            features.extend(h[::2]-h[1::2])
            zero.extend((.5*(d[::2]-d[1::2])).tolist())
            if len(features)%12==0 or len(features)==len(collection):
                print("NTO_PROBE_ENCODED",len(features),flush=True)
                np.savez_compressed(args.out/"frozen-pair-partial.npz",features=features,zero=zero)
    x=np.asarray(features)
    zero=np.array(zero)
    left=[official(r["qid"],r["a"],r["sources_a"]) for r in collection]
    right=[official(r["qid"],r["b"],r["sources_b"]) for r in collection]
    diff=np.array([b["s"]-a["s"] for a,b in zip(left,right)])
    weight=np.array([a["w"] for a in left])
    training=np.array([i for i,r in enumerate(collection) if r["part"]=="fit" and abs(diff[i])>1e-8])
    validation=np.array([i for i,r in enumerate(collection) if r["part"]=="held"])
    g=np.array([groups.at[r["qid"]] for r in collection])

    def model_fit(ids):
        xx=np.vstack([x[ids],-x[ids]])
        target=(diff[ids]>0).astype(int)
        yy=np.r_[target,1-target]
        importance=np.sqrt(weight[ids])*np.abs(diff[ids])
        reg=make_pipeline(StandardScaler(with_mean=False),
                          LogisticRegression(C=.018,fit_intercept=False,max_iter=350,random_state=SEED))
        reg.fit(xx,yy,logisticregression__sample_weight=np.r_[importance,importance])
        return reg

    cv=np.zeros(len(collection))
    for a,b in GroupKFold(3).split(training,groups=g[training]):
        reg=model_fit(training[a])
        cv[training[b]]=reg.decision_function(x[training[b]])
    fixed=[.0,.6,1.3,2.1,100.]
    threshold=max(reversed(fixed),key=lambda p:float((weight[training]*diff[training]*(cv[training]>p)).sum()))
    reg=model_fit(training)
    learned=reg.decision_function(x[validation])
    methods={"incumbent":np.zeros(len(validation),dtype=bool),
             "uncalibrated":zero[validation]>0,
             "learned":learned>0,
             "guarded":learned>threshold,
             "oracle":diff[validation]>0}
    out={}
    for name,pick in methods.items():
        w=weight[validation]
        delta=diff[validation]*pick
        values=[right[i] if choose else left[i] for i,choose in zip(validation,pick)]
        boot=np.random.default_rng(42).integers(len(pick),size=(4000,len(pick)))
        out[name]={"score":score.total(values),"switches":int(pick.sum()),
                   "paired_ci":(100*np.quantile((w*delta)[boot].sum(1)/w[boot].sum(1),[.025,.975])).tolist()}
    result={"fit":len(training),"held":len(validation),"threshold":threshold,"scores":out,
            "model_revision":REVISION,"pairs_sha256":fingerprint}
    import joblib
    joblib.dump(reg,args.out/"ordering-probe.joblib",compress=3)
    (args.out/"metrics.json").write_text(json.dumps(result,indent=2))
    print("NTO_PROBE_RESULT",json.dumps(result),flush=True)


if __name__=="__main__":
    with threadpool_limits(3):
        main()

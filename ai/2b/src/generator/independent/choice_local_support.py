"""Verify that a choice and the question refer to the same part of a post."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/choice-local-support")
LABELS = "abcd"
TOKEN = re.compile(r"[а-яa-z0-9]+")
CHOICE = re.compile(r"^[abcdабвг]\s*[:.)]\s*", re.I)
SENTENCES = re.compile(r"(?<=[.!?])\s+|\n+")
NEGATIVE = re.compile(r"\bне\s+(?:упомина|соответст|относит|указан|вход|произош|явля|был|состоял)|\bкроме\b|\bисключени")
THOUSANDS = re.compile(r"(?<=\d)[ \xa0\u202f](?=\d{3}(?!\d))")
STOP = set("что как это этот эта эти его ее они для была было были или при где когда сколько какой какая какие уже между если имеет есть над еще нет так тех тот том кто оба году года время после перед ответ вариант верно верный архив архиве публикация публикации новость новости сообщении известно согласно перечисленных".split())


def read(path):
    return pd.read_csv(path,dtype=str,keep_default_na=False).set_index("qid",verify_integrity=True)


def tokenize(text):
    return TOKEN.findall(THOUSANDS.sub("",text.lower().replace("ё","е")))


def stems(text):
    return [w[:5] if not w.isdigit() else w for w in tokenize(text) if w not in STOP and (len(w)>=3 or w.isdigit())]


def unique(values):
    return list(dict.fromkeys(values))


def choices(raw):
    options=json.loads(raw)
    assert isinstance(options,list) and len(options)==4
    return [CHOICE.sub("",option).strip() for option in options]


def nearest(values,allowed,n):
    if len(allowed)>n:
        ix=np.argpartition(-values[allowed],n-1)[:n]
        allowed=allowed[ix]
    return allowed[np.lexsort((allowed,-values[allowed]))]


def packet(question,options,current,ids,posts,sims,idf):
    whole=set(stems(question))
    option_words=[set(stems(v)) for v in options]
    all_words=set().union(*option_words)
    asked=whole-all_words or whole
    common=set.intersection(*option_words)
    own=[derived-common or derived for derived in option_words]
    needles=[tuple(tokenize(x)) for x in options]
    weights=lambda tokens:sum(idf.get(word,1.) for word in tokens)
    q_weight=max(weights(asked),1.)
    a_weight=[max(weights(words),1.) for words in own]
    first={p:i for i,p in enumerate(ids)}
    grouped=[{} for _ in LABELS]
    for pid in ids:
        content=posts[pid]
        lines=[s.strip() for s in SENTENCES.split(content) if s.strip()]
        for line in lines:
            tokens=tuple(tokenize(line))
            seen=set(stems(line))
            q=weights(asked&seen)/q_weight
            if q<.12:
                continue
            phrase=" "+" ".join(tokens)+" "
            cover=[weights(v&seen)/n for v,n in zip(own,a_weight)]
            exact=[bool(v and (" "+" ".join(v)+" ") in phrase) for v in needles]
            for i,val in enumerate(cover):
                if not val:
                    continue
                other=max(v for j,v in enumerate(cover) if j!=i)
                contrast=val-other
                quality=.47*q+.37*val+.13*exact[i]+.13*contrast+.10*sims[pid]
                row=(quality,q,val,float(exact[i]),contrast,float(sims[pid]))
                if pid not in grouped[i] or row[0]>grouped[i][pid][0]:
                    grouped[i][pid]=row
    proposals=[]
    all_best=[max((v[0] for v in rows.values()),default=0.) for rows in grouped]
    for i,rows in enumerate(grouped):
        order=sorted(rows,key=lambda p:(-rows[p][0],first[p]))
        features=rows[order[0]] if order else (0.,)*6
        lead=all_best[i]-max(v for j,v in enumerate(all_best) if j!=i)
        old=LABELS[i]==current["answer"]
        refs=unique([*order[:3],*current["evidence"]])[:5]
        if old:
            refs=current["evidence"]
        f=[*features,lead,len(order),sum(rows[p][3]>0 for p in order),old,
           sum(p in current["evidence"] for p in order[:3])]
        proposals.append((LABELS[i],refs,f))
    return proposals


def fit(keys,packets,gold,score,include_prior):
    rows=[]; labels=[]; weights=[]
    for k in keys:
        item=gold[k]
        for label,refs,features in packets[k]:
            rows.append(features if include_prior else features[:-2])
            labels.append(score.score_item(item,dict(answer=label,evidence=refs))["a"]>0)
            weights.append(np.sqrt(item["_w"]))
    model=make_pipeline(StandardScaler(),LogisticRegression(C=.25,max_iter=400,random_state=2026))
    return model.fit(rows,labels,logisticregression__sample_weight=weights)


def predict(k,packets,model,current,gate=None,include_prior=True):
    rows=packets[k]
    prob=model.predict_proba([f if include_prior else f[:-2] for _,_,f in rows])[:,1]
    i=int(prob.argmax())
    label,refs,features=rows[i]
    before=current[k]["answer"]
    if label==before or not features[0]:
        return None
    if gate:
        reference=prob[LABELS.index(before)] if before in LABELS else np.partition(prob,-2)[-2]
        if prob[i]<gate[0] or prob[i]-reference<gate[1]:
            return None
    return dict(answer=label,evidence=refs)


def run(test_prior=False):
    global OUT
    if test_prior:
        OUT=OUT.with_name("choice-local-support-prior")
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    story=next(INPUT.rglob("independent-story-ranks.json")).parent
    archive=next(INPUT.rglob("portable-evaluation.json")).parent/"reference/2b/e5-vectors.npy"
    fresh=next(p for p in INPUT.rglob("ranks.json") if p.parent.name=="contrastive-retrieval")
    assert sha256(fresh.read_bytes()).hexdigest()==json.loads(fresh.with_name("metrics.json").read_text())["sha256"]
    raw=json.loads((story/"independent-story-ranks.json").read_text())
    learned=json.loads(fresh.read_bytes())
    sys.path[:0]=[str(data),str(next(INPUT.rglob("split_by_ids.py")).parent)]
    import score,submission
    from split_by_ids import reader_folds

    train,test=[read(data/f"{part}.csv") for part in ("train","test")]
    q=pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    groups=read(data/"train_groups.csv").group.loc[train.index]
    baseline=pd.concat([read(story/f"pool-followup{s}.csv") for s in ("-oof","")])
    current={k:dict(answer=r.answer,evidence=list(map(int,r.evidence.split()))) for k,r in baseline.iterrows()}
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"])
    days=pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
    text={p:t for p,t in zip(posts.post_id,posts.text,strict=True)}
    dates={p:d for p,d in zip(posts.post_id,days,strict=True)}
    embeddings=np.load(archive,mmap_mode="r")
    assert len(embeddings)==len(q)+len(posts) and posts.post_id.is_unique
    ids=posts.post_id.to_numpy()
    positions={p:i for i,p in enumerate(ids)}
    vec=TfidfVectorizer(analyzer=stems,min_df=2,sublinear_tf=True,dtype=np.float32)
    lexical_docs=vec.fit_transform(posts.text)
    idf=dict(zip(vec.get_feature_names_out(),vec.idf_,strict=True))
    gold={g["id"]:g for g in score.load_gold([str(data/"train.csv")])}
    old={k:score.score_item(g,current[k]) for k,g in gold.items()}

    raw_packets,wide_packets={},{}
    for i,row in enumerate(q.itertuples()):
        if row.answer_format!="choice" or NEGATIVE.search(row.question.lower().replace("ё","е")):
            continue
        k=row.Index
        opts=choices(row.options)
        old_pool=unique([*current[k]["evidence"],*raw[k]["raw"][:13],*learned[k]["dense"][:13]])
        allowed=np.flatnonzero(days<=np.datetime64(row.asked_at))
        lex=(lexical_docs@vec.transform([row.question,*opts]).T).toarray()
        sim=embeddings[len(q):]@embeddings[i]
        sim=(sim-sim.min())/max(.01,sim.max()-sim.min())
        common=.55*lex[:,0]+.45*sim
        extra=[int(ids[j]) for n in range(1,5) for j in nearest(common+.66*lex[:,n],allowed,9)]
        wider=unique([*old_pool,*extra])
        assert all(dates[p]<=np.datetime64(row.asked_at) for p in wider)
        support={p:sim[positions[p]] for p in wider}
        raw_packets[k]=packet(row.question,opts,current[k],old_pool,text,support,idf)
        wide_packets[k]=packet(row.question,opts,current[k],wider,text,support,idf)
    print("NTO_CHOICE_SUPPORT_READY",len(raw_packets),flush=True)

    with_prior=(True,False) if test_prior else (True,)
    grid=[(include,confidence,gap) for include in with_prior
          for confidence in (.28,.38,.48,.58,.68) for gap in (.03,.08,.14,.23)]
    folds=reader_folds(train,groups,next(INPUT.rglob("four-ids-0.json")).parent)
    folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
    arms={mode:baseline.copy() for mode in ("fixed_search","option_search","guarded")}
    if test_prior:
        arms["text_only"]=baseline.copy()
    gates=[]
    for fit_ids,held in folds:
        keys=train.index[fit_ids].intersection(wide_packets)
        gains=[]
        for a,b in GroupKFold(3).split(keys,groups=groups.loc[keys]):
            models={include:fit(keys[a],wide_packets,gold,score,include) for include in with_prior}
            utility=Counter()
            for k in keys[b]:
                for gate in grid:
                    include,*limits=gate
                    pred=predict(k,wide_packets,models[include],current,limits,include)
                    if pred:
                        utility[gate]+=gold[k]["_w"]*(score.score_item(gold[k],pred)["s"]-old[k]["s"])
            gains.append(utility)
        valid=[g for g in grid if min(x[g] for x in gains)>=0 and sum(x[g]>0 for x in gains)>=2]
        gate=max(valid,key=lambda g:sum(x[g] for x in gains)) if valid else None
        gates.append(gate)
        raw_model=fit(keys,raw_packets,gold,score,True)
        models={include:fit(keys,wide_packets,gold,score,include) for include in with_prior}
        for k in q.index[held].intersection(wide_packets):
            options={
                "fixed_search":predict(k,raw_packets,raw_model,current),
                "option_search":predict(k,wide_packets,models[True],current),
                "guarded":predict(k,wide_packets,models[gate[0]],current,gate[1:],gate[0]) if gate else None,
            }
            if test_prior:
                options["text_only"]=predict(k,wide_packets,models[False],current,include_prior=False)
            for method,pred in options.items():
                if pred:
                    arms[method].loc[k]=pred["answer"]," ".join(map(str,pred["evidence"]))

    eligible=train.index.intersection(wide_packets)
    failures=[k for k in eligible if old[k]["a"]<0 and gold[k]["answer"] in LABELS]
    covered={}
    for name,packs in (("fixed_search",raw_packets),("option_search",wide_packets)):
        covered[name]=sum(any(a==gold[k]["answer"] and f[0]>0 and refs and refs[0] in gold[k]["_G"]
                              for a,refs,f in packs[k]) for k in failures)
    report={"baseline":score.total(old.values()),"questions":len(eligible),"wrong":len(failures),
            "correct_option_grounded":covered,"gates":gates,"arms":{}}
    for mode,frame in arms.items():
        files={}
        for part,subset in (("train",train),("test",test)):
            path=OUT/f"{mode}-{part}.csv"
            out=frame.loc[subset.index]
            out.to_csv(path)
            assert all(dates[int(p)]<=np.datetime64(subset.at[k,"asked_at"]) for k,r in out.iterrows() for p in r.evidence.split())
            assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(text))
            if part=="test":
                assert out.index.equals(read(data/"sample_submission.csv").index)
            files[part]=dict(changes=int(out.ne(baseline.loc[subset.index]).any(axis=1).sum()),sha256=sha256(path.read_bytes()).hexdigest())
        after={k:score.score_item(g,dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split()))
               for k,g in gold.items()}
        blocks=defaultdict(lambda:np.zeros(2))
        for k,before in old.items():
            blocks[groups[k]]+=before["w"]*np.array([after[k]["s"]-before["s"],1.])
        grouped=np.array(list(blocks.values()))
        resampled=grouped[np.random.default_rng(42).integers(len(grouped),size=(1200,len(grouped)))].sum(1)
        report["arms"][mode]=dict(S=score.total(after.values()),choice=score.total([after[k] for k in eligible]),
             CI=np.quantile(100*resampled[:,0]/resampled[:,1],[.025,.975]).tolist(),files=files)
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2))
    print("NTO_CHOICE_SUPPORT_RESULT",covered,{m:v["S"] for m,v in report["arms"].items()},flush=True)


if __name__=="__main__":
    with threadpool_limits(3):
        run()

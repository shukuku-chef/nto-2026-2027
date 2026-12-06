"""Learn the score gain of inserting a source from broad and neighbor retrieval."""

from collections import Counter
from datetime import date
import io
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

from isolated_reader_vote import FILES, FORMATS, INPUT, distance, pairwise_ci, read


OUT = Path("/kaggle/working/isolated-evidence-gain")
WORD = re.compile(r"[а-яa-z0-9]{3,}", re.I)
NUMBER = re.compile(r"(?<!\w)\d+(?:[,.]\d+)?")


def words(text):
    return {word[:5] for word in WORD.findall(text.lower().replace("ё","е"))}


def shortlist(values,n):
    order=np.argpartition(-values,n-1)[:n]
    return order[np.lexsort((order,-values[order]))]


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data=next(INPUT.rglob("qwen-nf4")).parent/"data"
    sys.path.insert(0,str(data))
    import score
    import submission

    broad=json.loads(next(INPUT.rglob("rankings.json")).read_text())
    near=json.loads(next(INPUT.rglob("neighbors.json")).read_text())
    with zipfile.ZipFile(next(INPUT.rglob("isolated-readers.zip"))) as bundle:
        train_bytes,held_bytes=[bundle.read("reference/2b/data/"+p) for p in ("train.csv","test.csv")]
        train,held=[read(io.BytesIO(raw)) for raw in (train_bytes,held_bytes)]
        readers={suffix:[read(io.BytesIO(bundle.read(name.removesuffix(".csv")+suffix+".csv")))
                         for name,_ in FILES] for suffix in ("-oof","")}
    groups=read(data/"train_groups.csv")["group"]
    assert len(train)==600 and len(held)==200 and "answer" not in held.columns
    assert set(groups.loc[train.index]).isdisjoint(groups.loc[held.index])
    assert set(broad["temporal"])==set(near["several-anchors"])==set(held.index)
    (OUT/"held-questions.csv").write_bytes(held_bytes)
    with TemporaryDirectory() as temp:
        path=Path(temp)/"train.csv"
        path.write_bytes(train_bytes)
        fit={r["id"]:r for r in score.load_gold([str(path)])}
    complete=read(data/"train.csv")
    position={key:i for i,key in enumerate(complete.index)}
    posts=pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    post_ids=posts.index.to_numpy()
    idx={pid:i for i,pid in enumerate(post_ids)}
    stamps=pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
    bodies=posts.text.to_dict()
    stored=np.load(next(INPUT.rglob("archive-vectors.npy")),mmap_mode="r")
    assert len(stored)==len(complete)+len(posts)
    vectors=stored[len(complete):]
    shadow=read(next(INPUT.rglob("shadow-trained.csv"))).loc[held.index]
    anchor_model=next(i for i,(name,_) in enumerate(FILES) if name.endswith("/grounded-support.csv"))
    fit_shadow=readers["-oof"][anchor_model]
    features,targets,weights=[],[],[]
    held_candidates={}
    with threadpool_limits(limits=3):
        for rows,origin,part in ((train,fit_shadow,"-oof"),(held,shadow,"")):
            for key, row in rows.iterrows():
                answer=origin.at[key,"answer"]
                if answer in {"skip","no_info"}:
                    continue
                old=[int(p) for p in origin.at[key,"evidence"].split()]
                cutoff=np.datetime64(row.asked_at)
                past=stamps<=cutoff
                observed,current=Counter(),Counter()
                resolved,valid=score.norm(answer,row.answer_format)
                for source in readers[part]:
                    val,okay=score.norm(source.at[key,"answer"],row.answer_format)
                    same=valid and okay and distance(val,resolved)<=.01
                    for rank,pid in enumerate(map(int,source.at[key,"evidence"].split())):
                        observed[pid]+=1/(1+rank)
                        if same:
                            current[pid]+=1/(1+rank)
                anchor_ids=[idx[p] for p in old[:3]]
                query=stored[position[key]]
                raw=np.vstack((query,vectors[anchor_ids])) @ vectors.T
                similarity=raw[0]
                similarity[~past]=-np.inf
                close=raw[1:].max(axis=0) if anchor_ids else np.zeros(len(posts),dtype=np.float32)
                if part=="-oof":
                    lexical=[int(post_ids[i]) for i in shortlist(similarity,64) if past[i]]
                    blended=.55*similarity+.45*close
                    neighbors=[int(post_ids[i]) for i in shortlist(blended,48) if past[i]]
                else:
                    lexical=list(dict.fromkeys([*broad["temporal"][key],*broad["lexical"][key],*broad["e5"][key]]))
                    neighbors=near["several-anchors"][key]
                options=[]
                subject=words(row.question)
                old_score=score.score_item(fit[key],dict(answer=answer,evidence=old))["s"] if key in fit else None
                seen=set(old)
                for pid in dict.fromkeys([*observed,*lexical,*neighbors]):
                    j=idx[pid]
                    if pid in seen or not past[j]:
                        continue
                    snippet=bodies[pid][:1800].lower()
                    local=words(snippet)
                    matches=len(subject&local)/max(1,len(subject))
                    best_sentence=max((len(subject&words(t))/max(1,len(subject))
                                       for t in re.split(r"(?<=[.!?…])\s+|\n+",snippet)),default=0)
                    mention=isinstance(resolved,float) and math.isfinite(resolved) and any(
                        score.correct(float(hit[0].replace(",",".")),resolved,"number") for hit in NUMBER.finditer(snippet))
                    lag=int((cutoff-stamps[j]).astype(int))
                    gap=min((abs(int((stamps[j]-stamps[k]).astype(int))) for k in anchor_ids),default=10000)
                    context=[float(similarity[j]),float(close[j]),matches,best_sentence,
                             math.log1p(lag),math.log1p(gap),observed[pid],current[pid],mention,len(old),
                             pid in neighbors,*(row.answer_format==kind for kind in FORMATS)]
                    for front,refs in ((False,[*old[:4],pid]),(True,[pid,*old[:4]])):
                        row_features=[*context,front]
                        if old_score is None:
                            options.append((pid,refs,row_features))
                        else:
                            s=score.score_item(fit[key],dict(answer=answer,evidence=refs))["s"]
                            features.append(row_features)
                            targets.append(s-old_score)
                            weights.append(fit[key]["_w"]/max(1,2*(len(observed)+len(lexical)+len(neighbors))))
                if old_score is None and options:
                    added=set(neighbors)-set(lexical)-set(observed)
                    held_candidates[key]=(options,added)
    print("Candidate source insertions",len(features),flush=True)
    model=HistGradientBoostingRegressor(max_iter=150,learning_rate=.055,max_leaf_nodes=15,min_samples_leaf=55,
                                        l2_regularization=1.5,random_state=42)
    outputs={name:shadow.copy() for name in ("broad-only","with-neighbors")}
    with threadpool_limits(limits=2):
        model.fit(features,targets,sample_weight=np.asarray(weights)/np.mean(weights))
        for key,(options,only_neighbors) in held_candidates.items():
            values=model.predict([r[2] for r in options])
            ordering=np.argsort(-values,kind="stable")
            for name in outputs:
                choice=next((i for i in ordering if name!="broad-only" or options[i][0] not in only_neighbors),None)
                if choice is not None and values[choice]>=.035:
                    outputs[name].at[key,"evidence"]=" ".join(map(str,options[choice][1]))
    gold={r["id"]:r for r in score.load_gold([str(data/"train.csv")]) if r["id"] in held.index}
    def evaluate(table):
        return {key:score.score_item(g,dict(answer=table.at[key,"answer"],evidence=table.at[key,"evidence"].split()))
                for key,g in gold.items()}
    origin=evaluate(shadow)
    metrics=dict(baseline=score.total(list(origin.values())),variants={})
    for name,table in outputs.items():
        path=OUT/f"{name}.csv"
        table.to_csv(path)
        assert table.answer.equals(shadow.answer)
        assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
            submission.read_csv(OUT/"held-questions.csv",["qid","answer_format"]),set(posts.index))
        assert all(stamps[idx[int(p)]]<=np.datetime64(held.at[k,"asked_at"])
                   for k,row in table.iterrows() for p in row.evidence.split())
        result=evaluate(table)
        metrics["variants"][name]=dict(S=score.total(list(result.values())),
                                        changes=int((table!=shadow).any(axis=1).sum()),
                                        ci=pairwise_ci(origin,result,groups))
    (OUT/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n")
    print(metrics,flush=True)


if __name__=="__main__":
    run()

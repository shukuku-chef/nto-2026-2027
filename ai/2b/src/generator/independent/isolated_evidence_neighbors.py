"""Expand frozen source pools using neighbors of the strongest candidate posts."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/isolated-evidence-neighbors")
BUDGET = 24


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid", verify_integrity=True)


def top(values, count):
    pick = np.argpartition(-values,count-1)[:count]
    return pick[np.lexsort((pick,-values[pick]))]


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    sys.path.insert(0,str(data))
    import score

    broad = next(INPUT.rglob("rankings.json")).parent
    pool = json.loads(next(INPUT.rglob("pools.json")).read_text())
    rankings = json.loads((broad/"rankings.json").read_text())
    questions = read(broad/"held-questions.csv")
    all_questions = read(data/"train.csv")
    assert len(questions)==200 and "answer" not in questions.columns
    assert set(questions.index)==set(pool) and all(set(arm)==set(pool) for arm in rankings.values())
    posts = pd.read_parquet(data/"corpus.parquet",columns=["post_id","date"]).set_index("post_id")
    doc_ids=posts.index.to_numpy()
    stamps=pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
    index={p:i for i,p in enumerate(doc_ids)}
    frozen=np.load(next(INPUT.rglob("archive-vectors.npy")),mmap_mode="r")
    assert len(frozen)==len(posts)+len(all_questions)
    documents=frozen[len(all_questions):]
    queries=frozen[all_questions.index.get_indexer(questions.index)]
    previous={k: set(pool[k]["sources"]) | {pid for arm in rankings.values() for pid in arm[k]}
              for k in questions.index}
    arms={name:{} for name in ("single-anchor","several-anchors")}
    with threadpool_limits(limits=3):
        for i,(key,row) in enumerate(questions.iterrows()):
            ordered=list(dict.fromkeys([*pool[key]["shadow"]["evidence"],*rankings["temporal"][key][:10]]))
            anchors=[]
            for pid in ordered:
                j=index[pid]
                if all(float(documents[j]@documents[p])<.93 for p in anchors):
                    anchors.append(j)
                if len(anchors)==3:
                    break
            movable=stamps<=np.datetime64(row.asked_at)
            movable[[index[p] for p in previous[key]]] = False
            directions=np.vstack((queries[i],documents[anchors]))
            cosine=directions @ documents.T
            subject=cosine[0]
            picks=[]
            for a,j in enumerate(anchors):
                gap=abs((stamps-stamps[j]).astype(int))
                local=.55*cosine[a+1]+.45*subject+.035*(gap<=7)
                local[~movable]=-np.inf
                result=top(local,BUDGET)
                picks.append([int(doc_ids[k]) for k in result if np.isfinite(local[k])])
            arms["single-anchor"][key]=picks[0] if picks else []
            if picks:
                candidates=sorted({p for block in picks for p in block},
                                  key=lambda p:(-max(1/(1+v.index(p)) for v in picks if p in v),p))
                arms["several-anchors"][key]=candidates[:BUDGET]
            else:
                arms["several-anchors"][key]=[]
        assert all(stamps[index[pid]]<=np.datetime64(questions.at[key,"asked_at"])
                   for arm in arms.values() for key,ids in arm.items() for pid in ids)
    written=OUT/"neighbors.json"
    written.write_text(json.dumps(arms,sort_keys=True)+"\n")
    digest=hashlib.sha256(written.read_bytes()).hexdigest()

    gold={g["id"]:g for g in score.load_gold([str(data/"train.csv")]) if g["id"] in questions.index}
    result={"pool_sha256":digest,"held":len(gold),"variants":{}}
    for name, additions in {"previous":{},**arms}.items():
        fixed,perfect=[],[]
        first,new_count=0,0
        for key,item in gold.items():
            available=previous[key] | set(additions.get(key,()))
            evidence=[p for p in item["_G"] if p in available][:5]
            old=set(item["_G"])&previous[key]
            new=set(item["_G"])&available-old
            first+=bool(new and not old)
            new_count+=bool(new)
            fixed.append(score.score_item(item,dict(answer=pool[key]["shadow"]["answer"],evidence=evidence)))
            perfect.append(score.score_item(item,dict(answer=item["answer"],evidence=evidence)))
        result["variants"][name]=dict(fixed_answers_ceiling=score.total(fixed),
                                      perfect_answers_ceiling=score.total(perfect),
                                      questions_with_new_source=new_count,questions_first_source=first)
    (OUT/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result,flush=True)


if __name__=="__main__":
    run()

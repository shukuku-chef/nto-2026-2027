"""Read numbers and dates using only independent dated retrieval."""
from collections import defaultdict
from datetime import date
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

CONTENT = Path("/content")
ASSETS = CONTENT / "nto-fourth-linear/assets/reference/2b/overnight"
DATA = ASSETS / "data"
OUT = CONTENT / "independent-numeric"
sys.path[:0] = [str(CONTENT/"pool-latent"),str(CONTENT/"nto-frontier"),str(DATA),str(ASSETS)]
import score
import submission
from quantities import candidates
from split_by_ids import reader_folds


def read(path):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False).set_index("qid")
    assert frame.index.is_unique
    return frame


def hit(values, item):
    fmt = item["answer_format"]
    target = score.norm(item["answer"], fmt)[0]
    return np.array([valid and score.correct(value,target,fmt)
                     for value,valid in (score.norm(a,fmt) for a in values)])


def grade(item, row):
    return score.score_item(item,{"answer":row.answer,"evidence":row.evidence.split()})


def run():
    OUT.mkdir(exist_ok=True)
    links = json.loads((CONTENT/"independent-retrieval/ranks.json").read_text())
    train,test = [read(DATA/f"{p}.csv") for p in ("train","test")]
    questions = pd.concat([train,test]).drop(columns=["answer","evidence","level"])
    q = list(questions.itertuples())
    posts = pd.read_parquet(DATA/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    dates = {p:date.fromisoformat(str(v)) for p,v in posts.date.items()}
    texts = posts.text.to_dict()
    groups = read(DATA/"train_groups.csv").group.loc[train.index]
    archive = pd.concat([read(CONTENT/"pool-followup-results"/f"pool-followup{s}.csv") for s in ("-oof","")])
    gold = {item["id"]:item for item in score.load_gold([str(DATA/"train.csv")])}
    numeric = [i for i,row in enumerate(q) if row.answer_format in ("number","date")]

    def packet(i, arm):
        ids = links[questions.index[i]][arm][:12]
        assert all(dates[p]<=date.fromisoformat(q[i].asked_at) for p in ids)
        return ids,[(texts[p],dates[p]) for p in ids]

    samples = {}
    for i in numeric:
        _, docs = packet(i,"raw")
        keys, feats, mass = candidates(q[i],docs,rich=True,programs=True)
        x = np.hstack([feats,mass]).astype(np.float32)
        samples[i] = keys,x
    print("NTO_NUMERIC_POOLS",len(samples),flush=True)

    def ranking_fit(fitting):
        xx,yy,weight = [],[],[]
        for i in fitting:
            if i not in samples:
                continue
            keys,x = samples[i]
            target = gold[questions.index[i]]
            y = hit(keys,target)
            k = np.count_nonzero(y)
            if not k:
                continue
            # Give comparable questions comparable weight despite different numbers of spans.
            w = np.where(y, .5/max(1,k), .5/max(1,len(y)-k))*np.sqrt(target["_w"])
            xx.append(x)
            yy.extend(y)
            weight.extend(w)
        return HistGradientBoostingClassifier(max_iter=118,max_leaf_nodes=15,min_samples_leaf=65,
                   learning_rate=.055,l2_regularization=2.5,random_state=42).fit(
                   np.vstack(xx),yy,sample_weight=np.asarray(weight)/np.mean(weight))

    def predict(i, arm, model):
        refs,docs = packet(i,arm)
        if arm=="raw":
            keys,feat = samples[i]
        else:
            keys,x,mass = candidates(q[i],docs,rich=True,programs=True)
            feat = np.hstack([x,mass])
        pred = model.predict_proba(feat)[:,1]
        top = np.argsort(-pred,kind="stable")[:12]
        best = keys[top[0]]
        traces = candidates(q[i],docs,trace_keys={keys[j] for j in top},rich=True)
        options = {}
        for j in top:
            a = keys[j]
            support = traces.get(a,[])
            src = []
            for proof in support[:2]:
                src.extend(refs[k] for k in (proof[1],proof[4]) if k<len(refs))
            evidence = [] if a in ("no_info","skip") else list(dict.fromkeys([*src,*refs]))[:5]
            options[a] = {"p":float(pred[j]),"evidence":evidence}
        return best,options,keys

    arms = ("raw","expansion")
    answer = {a:archive.copy() for a in arms}
    packs = {a:{} for a in arms}
    diag = defaultdict(lambda:np.zeros(9))
    folds = reader_folds(train,groups,ASSETS/"kaggle/four-output")
    folds.append((np.arange(len(train)),np.arange(len(train),len(questions))))
    for fold,(fit,held) in enumerate(folds):
        model=ranking_fit(fit)
        for i in held:
            if i not in samples:
                continue
            k=questions.index[i]
            for arm in arms:
                best,options,all_keys=predict(i,arm,model)
                answer[arm].loc[k]=[best," ".join(map(str,options[best]["evidence"]))]
                packs[arm][k]=options
                if k not in gold:
                    continue
                g=gold[k]
                row=grade(g,answer[arm].loc[k])
                base=grade(g,archive.loc[k])
                cand=hit(all_keys,g).any()
                top12=hit(list(options),g).any()
                top1=hit([best],g)[0]
                vector=g["_w"]*np.array([1,base["s"],row["s"],cand,top12,top1,row["grounded"],row["e"],len(all_keys)])
                for key in ["all",train.at[k,"level"],f"{train.at[k,'level']}/{g['answer_format']}"]:
                    diag[(key,arm)]+=vector
        print("NTO_NUMERIC_FOLD",fold,flush=True)
    report = {}
    for (slice_key,arm),(w,*v) in diag.items():
        report.setdefault(slice_key,{})[arm]=dict(zip(
                ("baseline","S","skyline","answer_top12","answer_top1","citation_hit","AP5","mean_candidates"),
                [*(100*x/w for x in v[:-1]),v[-1]/w]))
    files = {}
    for name in arms:
        for part,rows in [("train",train),("test",test)]:
            p = OUT/f"{name}-{part}.csv"
            pred = answer[name].loc[rows.index]
            pred.to_csv(p)
            assert all(dates[int(pid)]<=date.fromisoformat(rows.at[k,"asked_at"])
                       for k,row in pred.iterrows() for pid in row.evidence.split())
            assert not submission.validate_rows(submission.read_csv(p,["qid","answer","evidence"],exact=True),
                       submission.read_csv(DATA/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            if part == "test":
                assert pred.index.equals(read(DATA/"sample_submission.csv").index)
            with p.open("rb") as f:
                files[p.name]=file_digest(f,"sha256").hexdigest()
    (OUT/"candidate-packs.json").write_text(json.dumps(packs))
    (OUT/"metrics.json").write_text(json.dumps({"strata":report,"files":files},indent=2))
    print("NTO_INDEPENDENT_NUMERIC",json.dumps(report),flush=True)


if __name__=="__main__":
    with threadpool_limits(3):
        run()

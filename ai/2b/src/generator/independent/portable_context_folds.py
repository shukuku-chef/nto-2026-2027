"""Build dated retrieval contexts for the four story-disjoint outer folds."""

import argparse
from collections import defaultdict
from datetime import date
from hashlib import sha256
import io
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import torch

from isolated_context_packer import BUDGETS, fit_ranker, rank_questions
from isolated_reader_vote import INPUT, read
from isolated_temporal_retrieval import ANNOUNCEMENT, ASOF, lexical_scores, normalize, top_n, words


OUT = Path("/kaggle/working/portable-context-folds")
FORMATS = ("number", "date", "choice", "status", "yesno")


def held_folds(ids, groups, reserved):
    reserved = set(reserved)
    if len(reserved) != 200 or not reserved <= set(ids):
        raise ValueError("The original holdout must consist of 200 official question IDs")
    available = ids[~ids.isin(reserved)]
    held = [ids[ids.isin(reserved)]]
    all_groups = groups.loc[available]
    for _, validation in GroupKFold(3).split(available, groups=all_groups):
        held.append(available[validation])
    seen = set()
    for fold in held:
        story_groups = set(groups.loc[fold])
        fit_groups = set(groups.loc[ids[~ids.isin(fold)]])
        if len(fold) != 200 or seen & story_groups or fit_groups & story_groups:
            raise ValueError("Outer folds must contain 200 questions and disjoint stories")
        seen.update(story_groups)
    return held


def eligible_top(values,count,past):
    return [i for i in top_n(values,min(count,len(values))) if past[i] and np.isfinite(values[i])]


def expanded_sources(dense,sparse,past,dates,cutoff,passages,query_text,existing,anchors):
    naive_days=np.maximum(0,(cutoff-dates).astype(int))
    early=bool(ANNOUNCEMENT.search(query_text))
    current=bool(ASOF.search(query_text))
    bias=.07*np.minimum(1,naive_days/270)
    if early:
        temporal=dense+bias
    elif current:
        temporal=dense-bias
    else:
        temporal=dense-.35*bias
    hybrid=dense+.18*sparse
    wide=list(dict.fromkeys([*existing,*eligible_top(dense,128,past),
        *eligible_top(sparse,128,past),*eligible_top(temporal,96,past),*eligible_top(hybrid,96,past)]))
    available=past.copy()
    available[wide]=False
    diversified=list(anchors)
    for candidate in eligible_top(hybrid,24,past):
        if all(float(passages[candidate]@passages[anchor])<.93 for anchor in diversified):
            diversified.append(candidate)
        if len(diversified)>=3:
            break
    extra=set()
    for anchor in diversified:
        proximity=abs((dates-dates[anchor]).astype(int))<=7
        local=.48*dense+.52*(passages[anchor]@passages.T)+.035*proximity
        local[~available]=-np.inf
        extra.update(eligible_top(local,48,available))
    return [*wide,*sorted(extra)]


def candidate_bank(posts,questions,vectors, *, expanded=False, candidates_only=False,frozen_pools=None):
    post_ids = posts.index.to_numpy()
    dates = pd.to_datetime(posts.date).to_numpy(dtype="datetime64[D]")
    lexical, query = lexical_scores(posts.text.to_numpy(), questions.question)
    passages = vectors[len(questions):]
    bank, attachment = {}, {}
    positions = {pid:i for i,pid in enumerate(post_ids)} if frozen_pools is not None else {}
    with threadpool_limits(limits=3):
        for start in range(0, len(questions), 16):
            batch = questions.iloc[start:start+16]
            cos = vectors[start:start+len(batch)] @ passages.T
            for offset, row in enumerate(batch.itertuples()):
                cutoff = np.datetime64(row.asked_at)
                past = dates <= cutoff
                dense = cos[offset]
                dense[~past] = -np.inf
                sparse = np.asarray(lexical[:,query[start+offset].indices].sum(axis=1)).ravel()
                sparse /= max(1., sparse.max())
                sparse[~past] = -np.inf
                e5 = eligible_top(dense,64,past)
                lex = eligible_top(sparse,64,past)
                anchors = list(dict.fromkeys([*e5[:1],*lex[:1]]))
                near = set()
                anchor_strength=np.full(len(posts),-1.,dtype=np.float32)
                for anchor in anchors:
                    related=passages[anchor] @ passages.T
                    np.maximum(anchor_strength,related,out=anchor_strength)
                    similarity = .55*dense+.45*related
                    near.update(eligible_top(similarity,32,past))
                ids = list(dict.fromkeys([*e5,*lex,*sorted(near)]))
                query_text=normalize(row.question)
                if frozen_pools is not None:
                    ids = [positions[pid] for pid in frozen_pools[row.Index]]
                    if len(ids)!=len(set(ids)) or not past[ids].all():
                        raise ValueError(f"{row.Index} has duplicated or future candidates")
                elif expanded:
                    ids = expanded_sources(dense,sparse,past,dates,cutoff,passages,
                                           query_text,ids,anchors)
                if candidates_only:
                    bank[row.Index] = post_ids[ids].astype(int).tolist()
                    continue
                subject = words(row.question)
                format_flags = [row.answer_format==kind for kind in FORMATS]
                early=bool(ANNOUNCEMENT.search(query_text))
                current=bool(ASOF.search(query_text))
                features = []
                for i in ids:
                    overlap = len(subject & words(posts.text.iat[i][:1600]))/max(1,len(subject))
                    lag = np.log1p(int((cutoff-dates[i]).astype(int)))/8
                    features.append([dense[i],sparse[i],overlap,lag,i in near,anchor_strength[i],
                                     early*lag,current*lag,*format_flags])
                matrix = np.asarray(features,dtype=np.float32).reshape(len(ids),8+len(FORMATS))
                bank[row.Index] = post_ids[ids],matrix
                attachment[row.Index] = 8*passages[ids]*vectors[start+offset]
            if (start+16)%160==0:
                print("Prepared query candidates",start+16,flush=True)
    return bank, attachment


def main(expanded=False,headroom_only=False,pool_path=None,official_test_vectors=None):
    data = next(INPUT.rglob("qwen-nf4")).parent/"data"
    sys.path.insert(0,str(data))
    import score

    OUT.mkdir(exist_ok=True,parents=True)
    train = read(data/"train.csv")
    groups = read(data/"train_groups.csv")["group"]
    if official_test_vectors is None:
        with zipfile.ZipFile(next(INPUT.rglob("isolated-readers.zip"))) as archive:
            reserved = read(io.BytesIO(archive.read("reference/2b/data/test.csv")))
        questions = train.loc[:,reserved.columns]
        folds = held_folds(questions.index,groups,reserved.index)
        vectors_path = next(INPUT.rglob("archive-vectors.npy"),None)
    else:
        if headroom_only:
            raise ValueError("The official test has no labels for a retrieval ceiling")
        official_test = read(data/"test.csv")
        if len(train)!=800 or len(official_test)!=400 or set(train.index)&set(official_test.index):
            raise ValueError("Expected the disjoint official train and test splits")
        columns = ["question","asked_at","answer_format","unit","options"]
        questions = pd.concat([train.loc[:,columns],official_test.loc[:,columns]],verify_integrity=True)
        folds = [official_test.index]
        vectors_path = official_test_vectors
    posts = pd.read_parquet(data/"corpus.parquet",columns=["post_id","date","text"]).set_index("post_id")
    if vectors_path is None:
        vectors_path = Path("/tmp/portable-context-vectors.npy")
        with zipfile.ZipFile(next(INPUT.rglob("shadow.zip"))) as recipe, recipe.open("archive-vectors.npy") as stream:
            with vectors_path.open("wb") as target:
                shutil.copyfileobj(stream,target)
    vectors = np.load(vectors_path,mmap_mode="r")
    if len(vectors)!=len(questions)+len(posts):
        raise ValueError("The frozen archive vectors do not match questions and articles")
    torch.set_num_threads(2)
    frozen=None
    pool_sha=None
    if pool_path is not None:
        payload=pool_path.read_bytes()
        frozen=json.loads(payload)
        if set(frozen)!=set(questions.index):
            raise ValueError("Frozen candidate pools must cover every official training question")
        pool_sha=sha256(payload).hexdigest()
    bank,attachment = candidate_bank(posts,questions,vectors,expanded=expanded,candidates_only=headroom_only,
                                     frozen_pools=frozen)
    times = {key:date.fromisoformat(str(value)) for key,value in posts.date.items()}
    if headroom_only:
        if set(bank)!=set(questions.index) or any(times[p]>date.fromisoformat(questions.at[key,"asked_at"])
                for key,ids in bank.items() for p in ids):
            raise ValueError("The candidate pool does not match the official questions and dates")
        (OUT/"candidate-pools.json").write_text(json.dumps(bank,sort_keys=True)+"\n")
        gold = {item["id"]:item for item in score.load_gold([str(data/"train.csv")])}
        graded = []
        found = set()
        for key in questions.index:
            item=gold[key]
            cover=set(bank[key])
            support=[pid for pid in item["_G"] if pid in cover][:5]
            if support:
                found.add(key)
            graded.append(score.score_item(item,dict(answer=item["answer"],evidence=support)))
        report=dict(questions=len(graded),expanded=expanded,perfect_answers_ceiling=score.total(graded),
                   supported=len(found),mean_candidates=sum(map(len,bank.values()))/len(graded))
        (OUT/"candidate-headroom.json").write_text(json.dumps(report,indent=2)+"\n")
        print("Candidate headroom",report,flush=True)
        return
    for i,held in enumerate(folds):
        fold = OUT/(f"fold-{i}" if official_test_vectors is None else "official-test")
        fold.mkdir(exist_ok=True)
        fit = questions.index[~questions.index.isin(held)]
        questions.loc[held].to_csv(fold/"held-questions.csv")
        with TemporaryDirectory() as work:
            fit_csv = Path(work)/"train.csv"
            train.loc[fit].to_csv(fit_csv)
            gold_fit = {r["id"]:r for r in score.load_gold([str(fit_csv)])}
        rankings = {}
        for name,cover_all in (("interaction",False),("cover-all",True)):
            model = fit_ranker(bank,gold_fit,attachment,True,cover_all=cover_all,batch_documents=True)
            rankings[name] = dict(rank_questions(model,bank,attachment,held,True))
        fit_ranks = {}
        fit_groups = groups.loc[fit]
        for learn,read_only in GroupKFold(3).split(fit,groups=fit_groups):
            assert set(fit_groups.iloc[learn]).isdisjoint(fit_groups.iloc[read_only])
            model = fit_ranker(bank,{k:gold_fit[k] for k in fit[learn]},attachment,True,
                               cover_all=True,batch_documents=True)
            fit_ranks.update(rank_questions(model,bank,attachment,fit[read_only],True))
        assert set(fit_ranks)==set(fit)
        (fold/"train-context-ranks.json").write_text(json.dumps(fit_ranks,sort_keys=True)+"\n")
        (fold/"context-ranks.json").write_text(json.dumps(rankings,sort_keys=True)+"\n")
        print("Saved fold",i,flush=True)
    if official_test_vectors is not None:
        for name,rank in rankings.items():
            if not all(times[pid]<=date.fromisoformat(questions.at[key,"asked_at"])
                       for key,pids in rank.items() for pid in pids):
                raise ValueError(f"{name} produced future sources on the official test")
        report=dict(train=len(train),test=len(official_test),
                    rankings_sha256=sha256((fold/"context-ranks.json").read_bytes()).hexdigest())
        (fold/"retrieval-manifest.json").write_text(json.dumps(report,indent=2)+"\n")
        print("Official test retrieval",report,flush=True)
        return
    gold = {r["id"]:r for r in score.load_gold([str(data/"train.csv")])}
    across_folds = defaultdict(list)
    for i,held in enumerate(folds):
        fold = OUT/f"fold-{i}"
        rank_file = fold/"context-ranks.json"
        rankings = json.loads(rank_file.read_text())
        metrics = dict(questions=len(held),rankings_sha256=sha256(rank_file.read_bytes()).hexdigest(),variants={})
        for name,rank in rankings.items():
            assert all(times[pid]<=date.fromisoformat(questions.at[key,"asked_at"])
                       for key,pids in rank.items() for pid in pids)
            ceilings = {}
            for budget in BUDGETS:
                selected = {k:set(rank[k][:budget]) for k in held}
                rows = [score.score_item(gold[k],dict(answer=gold[k]["answer"],
                        evidence=[p for p in gold[k]["_G"] if p in selected[k]][:5])) for k in held]
                across_folds[(name,budget)].extend(rows)
                ceilings[budget] = score.total(rows)
            metrics["variants"][name] = ceilings
        (fold/"retrieval-ceilings.json").write_text(json.dumps(metrics,indent=2)+"\n")
        print("Fold ceilings",i,metrics,flush=True)
    aggregate = {"questions":len(questions),"candidate_pools_sha256":pool_sha,"variants":{}}
    for (name,budget),rows in across_folds.items():
        assert len(rows)==len(questions)
        aggregate["variants"].setdefault(name,{})[budget] = score.total(rows)
    (OUT/"retrieval-ceilings.json").write_text(json.dumps(aggregate,indent=2)+"\n")
    print("Combined retrieval ceilings",aggregate,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded",action="store_true")
    parser.add_argument("--headroom-only",action="store_true")
    parser.add_argument("--candidate-pools",type=Path)
    parser.add_argument("--official-test-vectors",type=Path)
    args=parser.parse_args()
    main(expanded=args.expanded,headroom_only=args.headroom_only,pool_path=args.candidate_pools,
         official_test_vectors=args.official_test_vectors)

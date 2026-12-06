"""Compare background-corrected retrieval against stronger existing searches."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from contrastive_background import evaluate, read


INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/background-merge")
SEED = 7639


def load(name):
    path = next(p for p in INPUT.rglob("ranks.json") if p.parent.name==name)
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    assert digest==json.loads(path.with_name("metrics.json").read_bytes())["sha256"]
    return json.loads(raw), digest


def merge(*lists):
    return list(dict.fromkeys(p for seq in lists for p in seq))


def reciprocal_ranks(*lists, bonus=()):
    weights = defaultdict(float)
    for docs in lists:
        for i,p in enumerate(docs):
            weights[p] += 1/(12+i)
    for i,p in enumerate(bonus):
        weights[p] += .75/(12+i)
    return sorted(weights, key=lambda p:(-weights[p],p))


def run(use_trained=False):
    out_dir = OUT.with_name("trained-background-merge") if use_trained else OUT
    out_dir.mkdir(exist_ok=True, parents=True)
    data = next(INPUT.rglob("qwen-nf4")).parent / "data"
    inputs = next(INPUT.rglob("independent-story-ranks.json")).parent
    new, background_hash = load("trained-contrastive-background" if use_trained else "contrastive-background")
    learned, learned_hash = load("contrastive-retrieval")
    clusters, cluster_hash = load("cluster-feedback")
    original = json.loads((inputs/"independent-story-ranks.json").read_bytes())
    sys.path.insert(0, str(data))
    import score
    import submission

    train, test = [read(data/f"{part}.csv") for part in ("train", "test")]
    gold = {item["id"]:item for item in score.load_gold([str(data/"train.csv")])}
    questions = pd.concat([train, test])
    groups = read(data/"train_groups.csv").group.loc[train.index]
    base = pd.concat([read(inputs/f"pool-followup{suffix}.csv") for suffix in ("-oof", "")])
    posts = pd.read_parquet(data/"corpus.parquet", columns=["post_id", "date"]).set_index("post_id")
    dates = posts.date.astype(str).to_dict()
    assert set(questions.index)==set(new)==set(learned)==set(original)==set(clusters)==set(base.index)
    ranking = {}
    union = {}
    arms = {method:base.copy() for method in ("old_search", "background_search", "cluster_search", "guarded")}
    for k,row in questions.iterrows():
        old = list(map(int, base.at[k,"evidence"].split()))
        answer = base.at[k,"answer"]
        weak = original[k]["expansion"][:48]
        tuned = learned[k]["adapted"][:48]
        prior = learned[k]["fixed"][:48]
        alternative = new[k]["joint" if use_trained else "selected"]
        topic = clusters[k]["time_clusters"]
        raw = new[k]["raw"]
        assert set(raw)==set(learned[k]["dense"])
        joint = (weak[:24], tuned[:24], prior[:24])
        control = reciprocal_ranks(*joint)
        if use_trained:
            background = reciprocal_ranks(*joint[:2], alternative[:24])
        else:
            background = reciprocal_ranks(*joint, bonus=alternative[:24])
        multi = reciprocal_ranks(*joint, bonus=topic[:24])
        all_rankings = {"raw":control[:72], "background":background[:72], "clusters":multi[:72],
                        "adjusted":alternative, "adapted":learned[k]["adapted"]}
        assert all(dates[p]<=row.asked_at for docs in all_rankings.values() for p in docs)
        ranking[k] = all_rankings
        archive = merge(old, weak, tuned)
        control_fill = [p for p in raw if p not in archive][:12]
        extra_adjusted = [p for p in alternative if p not in archive][:12]
        extra_topic = [p for p in topic if p not in archive][:12]
        union[k] = {"archive":archive, "raw":merge(archive, control_fill),
                    "background":merge(archive, extra_adjusted), "clusters":merge(archive, extra_topic)}
        if answer in ("skip", "no_info"):
            continue
        choices = {"old_search":merge(control, old)[:5], "background_search":merge(background, old)[:5],
                   "cluster_search":merge(multi, old)[:5], "guarded":old}
        if len(old)==5 and old[-1] not in control[:24]:
            for p in alternative[:3]:
                if p not in old and p in background[:4] and p in tuned[:10]:
                    choices["guarded"] = [*old[:4], p]
                    break
        for mode, docs in choices.items():
            arms[mode].at[k,"evidence"] = " ".join(map(str, docs))

    stats, ci = evaluate(ranking, gold, train, groups, score)
    top = defaultdict(lambda:np.zeros(6))
    for k,item in gold.items():
        target = set(item["_G"])
        if not target:
            continue
        for arm, docs in union[k].items():
            hits = [p for p in docs if p in target]
            vector = np.array([1., bool(hits), len(hits)>=2, len(hits), len(docs),
                               score.score_item(item, dict(answer=item["answer"], evidence=hits[:5]))["s"]])
            for key in ("all", f"{item['level']}/{item['answer_format']}"):
                top[key, arm] += vector*item["_w"]
    coverage = defaultdict(dict)
    for (key, arm), (w, hit, two, count, n, ceiling) in top.items():
        coverage[key][arm] = dict(hit=100*hit/w, two=100*two/w, mean_citations=count/w,
                                  documents=n/w, ceiling=100*ceiling/w)

    def measure(frame):
        return {k:score.score_item(item,dict(answer=frame.at[k,"answer"],evidence=frame.at[k,"evidence"].split()))
                for k,item in gold.items()}

    reference = measure(base)
    scores = {}
    for mode,frame in arms.items():
        files = {}
        for part,rows in (("train",train),("test",test)):
            out = frame.loc[rows.index]
            path = out_dir/f"{mode}-{part}.csv"
            assert out.answer.equals(base.loc[out.index,"answer"])
            assert all(dates[int(p)]<=rows.at[k,"asked_at"] for k,s in out.evidence.items() for p in s.split())
            if part=="test":
                assert out.index.equals(read(data/"sample_submission.csv").index)
            out.to_csv(path)
            assert not submission.validate_rows(submission.read_csv(path,["qid","answer","evidence"],exact=True),
                submission.read_csv(data/f"{part}.csv",["qid","answer_format"]),set(posts.index))
            files[part] = dict(changes=int(out.evidence.ne(base.loc[out.index,"evidence"]).sum()),
                               sha256=sha256(path.read_bytes()).hexdigest())
        after = measure(frame)
        blocks = defaultdict(lambda:np.zeros(2))
        for k,r in reference.items():
            blocks[groups[k]] += r["w"]*np.array([after[k]["s"]-r["s"],1.])
        samples = np.array(list(blocks.values()))
        boot = samples[np.random.default_rng(SEED).integers(len(samples),size=(1200,len(samples)))].sum(1)
        scores[mode] = dict(S=score.total(after.values()), files=files,
                            CI=np.quantile(100*boot[:,0]/boot[:,1],[.025,.975]).tolist())

    blobs = {name:json.dumps(value,sort_keys=True).encode() for name,value in (("ranks",ranking),("union",union))}
    for name,value in blobs.items():
        (out_dir/f"{name}.json").write_bytes(value)
    result = dict(baseline=score.total(reference.values()), scores=scores, union=coverage, rankings=stats, paired_difference_ci=ci,
                  inputs={"background":background_hash,"adapted":learned_hash,"clusters":cluster_hash},
                  sha256={k:sha256(data).hexdigest() for k,data in blobs.items()})
    (out_dir/"metrics.json").write_text(json.dumps(result,indent=2))
    print("NTO_BACKGROUND_MERGE", {name:v["S"] for name,v in scores.items()},flush=True)


if __name__ == "__main__":
    run()

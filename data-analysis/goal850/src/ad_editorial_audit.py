"""Prepare a blinded sample for an independent read of questionable ad posts."""
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression

from ad_semantic import HERE, ROOT, representation


def prepare():
    train, test = [pd.read_csv(ROOT / "data/9" / f"{name}.csv") for name in ("train", "test")]
    all_posts = pd.concat([train, test], ignore_index=True)
    saved = np.load(HERE / "ad_embeddings.npz")
    np.testing.assert_array_equal(saved["ids"], all_posts.id)
    x = representation(saved["vectors"], all_posts.channel)
    n = len(train)
    semantic = LogisticRegression(C=20, max_iter=1600).fit(x[:n], train.is_ad).decision_function(x[n:])
    semantic = rankdata(semantic) / (len(test) + 1)
    accepted = pd.read_csv(HERE / "task_09_centre.csv")
    np.testing.assert_array_equal(test.id, accepted.id)
    baseline = rankdata(accepted.is_ad) / (len(test) + 1)

    # The largest uncertain ranks and the largest disagreement are separate sampling strata.
    ambiguous = (baseline >= .56) & (baseline < .93)
    rng = np.random.default_rng(128706)
    disagreement = np.abs(logit(baseline) - logit(semantic)) * (0.25 + .75 * ambiguous)
    changes = np.argsort(disagreement)[-65:]
    middle = rng.choice(np.flatnonzero(ambiguous & ~np.isin(np.arange(len(test)), changes)), 75, replace=False)
    chosen = np.r_[changes, middle]
    target = test.iloc[chosen][["id", "text"]].assign(source="test", rank=baseline[chosen], semantic=semantic[chosen])

    oof = pd.read_csv(HERE / "ad_timing_oof.csv.gz").query('scheme == "original"').set_index("id")
    original = train.join(oof[["base"]], on="id", validate="one_to_one")
    original["rank"] = rankdata(original.base) / (n + 1)
    seen = pd.read_csv(HERE / "ad_blind.csv").id
    support = original.loc[original["rank"].between(.55, .97) & ~original.id.isin(seen)]
    control = support.sample(n=55, random_state=44219)[["id", "text", "rank"]].assign(source="train")
    plan = pd.concat([target, control], ignore_index=True).sample(frac=1, random_state=717).reset_index(drop=True)
    plan.index.name = "case"
    plan.to_csv(HERE / "ad_editorial_plan.csv")
    plan[["text"]].to_csv(HERE / "ad_editorial_blind.csv")


def summarize():
    from sklearn.metrics import roc_auc_score

    plan = pd.read_csv(HERE / "ad_editorial_plan.csv").set_index("case")
    audit = pd.read_csv(HERE / "ad_editorial_answers.tsv", sep="\t", header=None, names=["case", "judge"]).set_index("case")
    assert audit.index.is_unique and audit.judge.isin([-2, -1, 0, 1, 2]).all()
    frame = plan.join(audit, how="inner", validate="one_to_one")
    train = pd.read_csv(ROOT / "data/9/train.csv").set_index("id")
    control = frame.loc[frame.source.eq("train")].join(train[["is_ad"]], on="id")
    print(pd.crosstab(control.judge, control.is_ad).to_string())
    if control.is_ad.nunique() != 2:
        return
    print("Baseline sampled train AUC", roc_auc_score(control.is_ad, control["rank"]))
    print("Independent read sampled train AUC", roc_auc_score(control.is_ad, control.judge))
    for scale in (.35, .7, 1.4):
        score = expit(logit(control["rank"]) + scale * control.judge)
        print("Paired AUC", scale, roc_auc_score(control.is_ad, score))
    changed = frame.loc[frame.source.eq("test")]
    print("Test audit label counts", changed.judge.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    if "--summarize" in sys.argv:
        summarize()
    else:
        prepare()

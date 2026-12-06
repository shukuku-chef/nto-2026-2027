"""Re-estimate issue priors using rows with one compatible rounded score."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data/8"
WORK = ROOT / "work/B/8"
CATEGORICAL = ["product", "city", "plan", "channel"]
NUMERICAL = ["tenure_months", "prev_tickets"]


def masks(data, split):
    [cache] = list(WORK.glob(f"cache_{split}_*.npy"))
    values = np.load(cache, allow_pickle=False)
    m = np.abs(values - data.score.to_numpy()[:, None]) <= .0005005
    assert m.any(axis=1).all()
    return m


def prior(train, query, mask, weight, method):
    tight = mask.sum(axis=1) == 1
    extra = query.loc[tight].assign(issue_code=mask[tight].argmax(axis=1))
    data = pd.concat([train, extra], ignore_index=True)
    importance = np.r_[np.ones(len(train)), np.full(len(extra), weight)]
    if method == "product":
        count = pd.crosstab(
            data["product"], data.issue_code, values=importance, aggfunc="sum",
        ).reindex(columns=np.arange(10), fill_value=0)
        p = count.reindex(query["product"]).fillna(0).to_numpy() + 1
    else:
        features = ColumnTransformer([
            ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("numbers", StandardScaler(), NUMERICAL),
        ])
        x, v = features.fit_transform(data), features.transform(query)
        fit = LogisticRegression(C=.0075, max_iter=500).fit(x, data.issue_code, sample_weight=importance)
        p = fit.predict_proba(v)
    return np.argmax(np.where(mask, p, -np.inf), axis=1)


if __name__ == "__main__":
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    tr_mask = masks(train, "train")
    te_mask = masks(test, "test")
    truth = train.issue_code.to_numpy()
    assert tr_mask[np.arange(len(train)), truth].all()
    groups = train[CATEGORICAL + NUMERICAL].astype(str).agg("|".join, axis=1)
    plans = {
        "grouped": GroupKFold(5).split(train, truth, groups),
        **{str(s): StratifiedKFold(5, shuffle=True, random_state=s).split(train, truth)
           for s in (1926, 772, 39127)},
    }
    results = []
    for scheme, views in plans.items():
        for i, (a, b) in enumerate(views):
            use = tr_mask[b].sum(axis=1) > 1
            for weight in (0., .5, 1.):
                for method in ("product", "logistic"):
                    p = prior(train.iloc[a], train.iloc[b], tr_mask[b], weight, method)
                    results.append(dict(scheme=scheme, fold=i, weight=weight, method=method,
                                        correct=int((p[use] == truth[b][use]).sum()), ambiguous=int(use.sum())))
    table = pd.DataFrame(results)
    table.to_csv(HERE / "support_prior_cv.csv", index=False)
    print(table.pivot_table(index=["method", "weight"], columns="scheme", values="correct", aggfunc="sum"))
    same = prior(train, test, te_mask, 0., "product")
    for method in ("product", "logistic"):
        alternative = prior(train, test, te_mask, 1., method)
        print(method, "changed", int((alternative != same).sum()))

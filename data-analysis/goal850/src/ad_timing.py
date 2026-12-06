"""Use posting intervals and engagement relative to nearby posts in the same channel."""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "work/C/top2"
sys.path.insert(0, str(SOURCE))
from style_run import splits as original_splits
from stress import stress_splits, thin


def contextual(frame):
    source = frame.loc[:, ["id", "channel", "date", "views"]].copy()
    source["date"] = pd.to_datetime(source.date)
    source["logviews"] = np.log1p(source.views)
    source = source.sort_values(["channel", "date", "id"])
    rows = []
    for _, posts in source.groupby("channel", sort=False):
        days = (posts.date - pd.Timestamp("2023-09-01")).dt.total_seconds().to_numpy() / 86400
        views = posts.logviews.to_numpy()
        dist = days[:, None] - days[None, :]
        count = np.arange(len(days))
        same = np.eye(len(days), dtype=bool)
        prior = (dist >= 0) & ~same
        later = (dist <= 0) & ~same
        data = {"id": posts.id.to_numpy()}
        second = posts.date.dt.second.to_numpy()
        minute = posts.date.dt.minute.to_numpy()
        hour = posts.date.dt.hour.to_numpy()
        weekday = posts.date.dt.dayofweek.to_numpy()
        markers = {
            "rounded_minute": minute % 5 == 0,
            "rounded_second": second == 0,
            "rounded_both": (minute % 5 == 0) & (second == 0),
            "hour_boundary": np.minimum(minute, 60 - minute) <= 2,
            "half_hour_boundary": np.minimum(minute % 30, 30 - minute % 30) <= 2,
            "first_seconds": second <= 5,
            "late": (hour >= 21) | (hour <= 6),
            "weekend": weekday >= 5,
        }
        for key, active in markers.items():
            rate = (active.sum() - active + 2) / (len(active) + 3)
            data["clock_" + key] = active.astype(float)
            data["clock_rel_" + key] = active - rate
        for key, mask in (("prior", prior), ("later", later)):
            dt = np.where(mask, np.abs(dist), np.inf)
            shortest = np.minimum(dt.min(axis=1), 60)
            data[key + "_gap"] = np.log1p(24 * shortest)
        for width in (2, 10, 35, 120):
            weight = np.exp(-np.abs(dist) / width)
            weight[count, count] = 0
            n = weight.sum(axis=1)
            avg = (weight @ views + 2 * np.median(views)) / (n + 2)
            diff = views - avg
            threshold = (views[:, None] > views[None, :]).astype(float)
            ties = .5 * (views[:, None] == views[None, :])
            pct = (np.sum(weight * (threshold + ties), axis=1) + 1) / (n + 2)
            data[f"delta_{width}"] = diff
            data[f"percentile_{width}"] = pct
            data[f"density_{width}"] = np.log1p(n)
        rows.append(pd.DataFrame(data))
    return pd.concat(rows, ignore_index=True).set_index("id")


def fit_timing(features, labels):
    scaler = StandardScaler().fit(features)
    clf = LogisticRegression(C=.05, max_iter=500)
    clf.fit(scaler.transform(features), labels)
    # Normalize across scenarios with different base frequencies.
    average = np.mean(labels)
    return lambda x: clf.decision_function(scaler.transform(x)) - logit(average)


def fit_timing_nonlinear(features, labels):
    classifier = HistGradientBoostingClassifier(
        learning_rate=.08, max_iter=110, max_leaf_nodes=9, min_samples_leaf=65, l2_regularization=7.
    ).fit(features, labels)
    average = np.mean(labels)
    return lambda x: classifier.decision_function(x) - logit(average)


def submission():
    train = pd.read_csv(ROOT / "data/9/train.csv")
    test = pd.read_csv(ROOT / "data/9/test.csv")
    features = contextual(pd.concat([train, test], ignore_index=True))
    incumbent = pd.read_csv(ROOT / "outbox/C_9_v3.csv")
    np.testing.assert_array_equal(incumbent.id, test.id)
    adjustment = fit_timing(features.loc[train.id], train.is_ad)(features.loc[test.id])
    ranks = rankdata(incumbent.is_ad) / (len(test) + 1)
    answer = incumbent.assign(is_ad=expit(logit(ranks) + .10 * adjustment))
    assert np.isfinite(answer.is_ad).all()
    answer.to_csv(HERE / "task_09_timing.csv", index=False)


def evaluate():
    train = pd.read_csv(ROOT / "data/9/train.csv")
    test = pd.read_csv(ROOT / "data/9/test.csv")
    features = contextual(pd.concat([train, test], ignore_index=True))
    splits = {**original_splits(train), **{k: [v] for k, v in stress_splits(train).items()}}
    variants = {"all": features.columns[~features.columns.str.startswith("clock_")].tolist(),
                "all_clock": features.columns.tolist(),
                "nonlinear": features.columns.tolist(),
                "engagement": features.filter(regex="^(delta|percentile)").columns.tolist(),
                "posting": features.filter(regex="gap$|^density").columns.tolist(),
                "clock": features.filter(regex="^clock_").columns.tolist()}
    results = []
    selected = []
    for scheme, folds in splits.items():
        for fold, (a, b) in enumerate(folds):
            heldout = pd.read_csv(SOURCE / f"release_oof_{scheme}_{fold}.csv").set_index("id")
            fit_rows = train.iloc[a]
            if scheme == "thinned":
                fit_rows = thin(fit_rows)
            np.testing.assert_array_equal(heldout.index, train.id.iloc[b])
            base = heldout.release.to_numpy()
            y = heldout.label.to_numpy()
            base_rank = rankdata(base) / (len(base) + 1)
            use = heldout.unique_campaign.astype(bool).to_numpy()
            baseline, unique_base = roc_auc_score(y, base), roc_auc_score(y[use], base[use])
            for name, columns in variants.items():
                fit = fit_timing_nonlinear if name == "nonlinear" else fit_timing
                adjust = fit(features.loc[fit_rows.id, columns], fit_rows.is_ad)(
                    features.loc[heldout.index, columns]
                )
                for coeff in (.05, .10, .15, .30):
                    pred = expit(logit(base_rank) + coeff * adjust)
                    results.append(dict(scheme=scheme, fold=fold, model=name, scale=coeff,
                                        delta=roc_auc_score(y, pred) - baseline,
                                        delta_unique=roc_auc_score(y[use], pred[use]) - unique_base))
                    if name == "all_clock" and coeff == .10:
                        selected.append(pd.DataFrame({"scheme": scheme, "fold": fold, "id": heldout.index,
                                                       "channel": heldout.channel.to_numpy(),
                                                       "label": y, "base": base, "candidate": pred}))
    out = pd.DataFrame(results)
    out.to_csv(HERE / "ad_timing_cv.csv", index=False)
    pd.concat(selected, ignore_index=True).to_csv(HERE / "ad_timing_oof.csv.gz", index=False)
    print(out.pivot_table(index=["model", "scale"], columns="scheme", values="delta").round(6).to_string())
    print(out.pivot_table(index=["model", "scale"], columns="scheme", values="delta_unique").round(6).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", action="store_true")
    args = parser.parse_args()
    if args.submission:
        submission()
    else:
        evaluate()

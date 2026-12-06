"""Screen an independent tabular foundation model on the two noisy-label tasks."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLClassifier
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "work/C/5"))
sys.path.insert(0, str(ROOT / "work/B/2"))
from counts_features import matrices, posterior
from mixture import mixture


def prior(checkpoint, x, y, q):
    classifier = TabICLClassifier(
        n_estimators=2, batch_size=1, model_path=checkpoint, allow_auto_download=False,
        device="cpu", n_jobs=4, random_state=194837, use_amp=False, verbose=False
    )
    return classifier.fit(x, y).predict_proba(q)[:, 1]


def mixture_scores(base, prediction):
    p = rankdata(prediction) / (len(prediction) + 1)
    original = rankdata(base) / (len(base) + 1)
    return {"incumbent": original, "TabICL": p, "mix_15": .85 * original + .15 * p,
            "mix_30": .70 * original + .30 * p}


def apple_experiment(checkpoint):
    train = pd.read_csv(ROOT / "data/2/train.csv")
    test = pd.read_csv(ROOT / "data/2/test.csv")
    frame = pd.concat([train.drop(columns="spoiled"), test], ignore_index=True)
    y = train.spoiled.to_numpy()
    common = ((train.temperature <= 6) & (train.storage_days >= 10)).to_numpy()
    bins = frame.variety + "_" + (frame.storage_days // 10).astype(str)
    ratio = bins.iloc[len(train):].value_counts(normalize=True) / bins.iloc[:len(train)][common].value_counts(normalize=True)
    weight = bins.iloc[:len(train)].map(ratio).fillna(0).to_numpy()
    scenarios = {
        "grouped": GroupKFold(4).split(train, y, train.storage_days),
        "new_shuffle": StratifiedKFold(4, shuffle=True, random_state=61211).split(train, y),
    }
    results = []
    for scheme, folds in scenarios.items():
        for i, (a, b) in enumerate(folds):
            state = {}
            x, cold, _ = matrices(frame, a, state)
            extra = posterior(cold, frame.spots.to_numpy(), a)
            extra = .5 * StandardScaler().fit(extra[a]).transform(extra)
            x, cold = (np.column_stack([values, extra]) for values in (x, cold))
            logit = LogisticRegression(C=1, max_iter=500).fit(x[a], y[a])
            q = b[common[b]]
            baseline = logit.decision_function(cold[q])
            use = a[common[a]]
            p = prior(checkpoint, cold[use], y[use], cold[q])
            for name, value in mixture_scores(baseline, p).items():
                results.append(dict(scheme=scheme, fold=i, name=name,
                                    auc=roc_auc_score(y[q], value, sample_weight=weight[q])))
            print("apple", scheme, i, {item["name"]: item["auc"] for item in results[-4:]}, flush=True)
    return results


def fraud_experiment(checkpoint):
    train = pd.read_csv(ROOT / "data/5/train.csv")
    numerics = train.drop(columns=["fake", "id", "annotator_id"])
    features = pd.get_dummies(numerics, columns=["category"], dtype=float).to_numpy()
    group = train.annotator_id.to_numpy()
    y = np.where(group == "A03", 1 - train.fake, train.fake)
    results = []
    for i, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=61211).split(
        train, train.annotator_id + train.fake.astype(str),
    )):
        base = mixture(train.iloc[a], train.iloc[b], 2)
        cleanest = a[group[a] == "A03"]
        allowed = a[group[a] != "A07"]
        # Retain the inverted annotator and a matched sample from the remaining annotators.
        others = np.setdiff1d(allowed, cleanest)
        rng = np.random.default_rng(7461 + i)
        mix = np.r_[cleanest, rng.choice(others, size=1600, replace=False)]
        p = prior(checkpoint, features[mix], y[mix], features[b])
        for tag, use in (("other", ~np.isin(group[b], ["A03", "A07"])), ("A03", group[b] == "A03")):
            for name, values in mixture_scores(base[use], p[use]).items():
                results.append(dict(scheme=tag, fold=i, name=name, auc=roc_auc_score(y[b][use], values)))
        print("fraud", i, {item["name"]: item["auc"] for item in results[-8:-4]}, flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("task", choices=("2", "5"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    routine = apple_experiment if args.task == "2" else fraud_experiment
    result = pd.DataFrame(routine(args.checkpoint))
    result.to_csv(HERE / f"tabular_prior_{args.task}.csv", index=False)
    print(result.pivot_table(index="name", columns="scheme", values="auc").to_string())

"""Separate the effects of spoilage during storage and warm laboratory conditions."""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "work/B/2"))
from counts_features import matrices, posterior


def fit_hazard(x, causes, warm, y):
    p = x.shape[1]
    q = causes.shape[1]

    def objective(param):
        linear = x @ param[:p]
        extra = causes @ param[p:]
        base_magnitude = np.exp(np.clip(linear, -13, 5))
        extra_magnitude = np.exp(np.clip(extra, -13, 5)) * warm
        cumulative = base_magnitude + extra_magnitude
        log_prob = np.log(-np.expm1(-cumulative))
        loss = np.sum((1 - y) * cumulative - y * log_prob)
        delta = (1 - y) - y / np.expm1(np.minimum(cumulative, 48))
        first = x.T @ (delta * base_magnitude * (np.abs(linear) < 13) * (linear < 5))
        second = causes.T @ (delta * extra_magnitude * (np.abs(extra) < 13) * (extra < 5))
        reg = np.r_[np.ones(p), np.full(q, 4.)]
        reg[0], reg[p] = 0., .05
        return loss + .5 * np.dot(reg * param, param), np.r_[first, second] + reg * param

    initial = np.zeros(p + q)
    initial[0], initial[p] = -1., -.6
    fitted = minimize(objective, initial, jac=True, method="L-BFGS-B", options={"maxiter": 340, "ftol": 1e-10})
    if not fitted.success:
        raise RuntimeError(fitted.message)
    return fitted.x[:p]


def scores(a, b, frame, y):
    state = {}
    x, cold, _ = matrices(frame, a, state)
    count = posterior(cold, frame.spots.to_numpy(), a)
    count = .5 * StandardScaler().fit(count[a]).transform(count)
    full = np.column_stack([x, count])
    cold_full = np.column_stack([cold, count])
    model = LogisticRegression(C=1, max_iter=500).fit(full[a], y[a])
    basic = model.decision_function(cold_full[b])
    yield "counts", basic
    keep = [i for i in range(cold_full.shape[1]) if i != state["columns"].index("warm")]
    stable = np.column_stack([np.ones(len(frame)), cold_full[:, keep]])
    heat = np.maximum(0., frame.temperature.to_numpy() - 5) / 8
    pos = np.flatnonzero([field in {"firmness", "storage_days", "log_gas", "log_spots"} for field in state["columns"]])
    for mode in ("common extra", "varying extra"):
        cause = np.ones((len(frame), 1)) if mode == "common extra" else np.column_stack([np.ones(len(frame)), cold[:, pos]])
        trained = fit_hazard(stable[a], cause[a], heat[a], y[a])
        out = stable[b] @ trained
        yield mode, out
        # Normalize the score's scale from the training partition before averaging ranks.
        l_base = model.decision_function(cold_full[a]).std()
        l_alt = (stable[a] @ trained).std()
        yield "mixed " + mode, .65 * basic / l_base + .35 * out / l_alt


def evaluate(make_submission=False):
    train = pd.read_csv(ROOT / "data/2/train.csv")
    test = pd.read_csv(ROOT / "data/2/test.csv")
    merged = pd.concat([train.drop(columns="spoiled"), test], ignore_index=True)
    y = train.spoiled.to_numpy()
    if make_submission:
        indices = np.arange(len(train), len(merged))
        models = [
            dict(scores(a, indices, merged, y))["mixed common extra"]
            for a, _ in StratifiedKFold(5, shuffle=True, random_state=10633).split(train, y)
        ]
        reference = pd.read_csv(ROOT / "data/2/sample_submission.csv")
        np.testing.assert_array_equal(reference.id, test.id)
        reference.assign(spoiled=expit(np.mean(models, axis=0))).to_csv(
            HERE / "task_02_hazards.csv", index=False
        )
        return
    common = ((train.temperature <= 6) & (train.storage_days >= 10)).to_numpy()
    cells = merged.variety + "_" + (merged.storage_days // 10).astype(str)
    ratio = cells.iloc[len(train):].value_counts(normalize=True) / cells.iloc[:len(train)][common].value_counts(normalize=True)
    weights = cells.iloc[:len(train)].map(ratio).fillna(0).to_numpy()
    schemes = {
        "grouped": GroupKFold(5).split(train, y, train.storage_days),
        **{str(s): StratifiedKFold(5, shuffle=True, random_state=s).split(train, y) for s in (2011, 81464, 10633)},
    }
    report = []
    for name, folds in schemes.items():
        oof = {}
        for a, b in folds:
            for label, p in scores(a, b, merged, y):
                oof.setdefault(label, np.zeros(len(y)))[b] = p
        for label, p in oof.items():
            report.append(dict(scheme=name, model=label,
                               auc=roc_auc_score(y[common], p[common], sample_weight=weights[common])))
    results = pd.DataFrame(report)
    results.to_csv(HERE / "apple_hazard_cv.csv", index=False)
    print(results.pivot(index="model", columns="scheme", values="auc").to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", action="store_true")
    evaluate(parser.parse_args().submission)

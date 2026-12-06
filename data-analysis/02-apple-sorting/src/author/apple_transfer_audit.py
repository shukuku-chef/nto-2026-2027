"""Compare temperature-dependent slopes and cold-weighted training to the counts model."""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from apple_counts import matrices, posterior
from check_submission import validate
from solve import OUT, inputs, save


VARIANTS = ("counts", "thermal_slopes", "cold_weighted", "pooled")


def predictions(frame, labels, fit):
    observed, neutral, _ = matrices(frame, fit)
    latent = posterior(neutral, frame.spots.to_numpy(), fit)
    latent = .5 * StandardScaler().fit(latent[fit]).transform(latent)
    x = np.column_stack([observed, latent])
    z = np.column_stack([neutral, latent])
    heat = np.maximum(frame.temperature.to_numpy() - 5, 0)
    sample_weight = .3 + .7 * np.exp(-heat[fit] / 3)
    # Thermal interactions absorb changes in predictor slopes during warm storage.
    # Evaluate every fruit at the same reference heat, where these terms vanish.
    interactions = .15 * (heat / 5)[:, None] * z[:, [0, 3, 4, 5, 6, -4, -2, -1]]
    base = LogisticRegression(C=1, max_iter=1000).fit(x[fit], labels[fit])
    thermal = LogisticRegression(C=1, max_iter=1000).fit(
        np.column_stack([x, interactions])[fit], labels[fit]
    )
    weighted = LogisticRegression(C=1, max_iter=1000).fit(
        x[fit], labels[fit], sample_weight=sample_weight
    )
    p0 = base.predict_proba(z)[:, 1]
    p1 = thermal.predict_proba(np.column_stack([z, np.zeros_like(interactions)]))[:, 1]
    p2 = weighted.predict_proba(z)[:, 1]
    return np.column_stack([p0, p1, p2, .5 * p0 + .25 * (p1 + p2)])


def main():
    train, test, sample = inputs(2)
    y = train.spoiled.to_numpy()
    frame = pd.concat([train.drop(columns="spoiled"), test], ignore_index=True)
    days = train.storage_days.to_numpy()
    age = (days >= test.storage_days.min()) & (days <= test.storage_days.max())
    cold = age & (train.temperature.to_numpy() <= 6)
    narrower = cold & (train.temperature.to_numpy() <= 4)
    cells = frame.variety + "_" + (frame.storage_days // 10).astype(str)
    ratio = cells.iloc[len(y):].value_counts(normalize=True) / cells.iloc[:len(y)][cold].value_counts(normalize=True)
    weight = cells.iloc[:len(y)].map(ratio).fillna(0).to_numpy()
    splits = {
        str(seed): StratifiedKFold(5, shuffle=True, random_state=seed).split(train, y)
        for seed in (1723, 2011, 9871)
    }
    splits["storage_day"] = GroupKFold(5).split(train, y, days)
    rows = {}
    tests = []
    for name, folds in splits.items():
        oof = np.empty((len(y), len(VARIANTS)))
        for a, b in folds:
            p = predictions(frame, y, a)
            oof[b] = p[b]
            tests.append(p[len(y):])
        rows[name] = {
            variant: {
                "weighted_auc": roc_auc_score(y[cold], p[cold], sample_weight=weight[cold]),
                "under_4_auc": roc_auc_score(y[narrower], p[narrower]),
            }
            for variant, p in zip(VARIANTS, oof.T)
        }
    gain = np.array([
        [row[v]["weighted_auc"] - row["counts"]["weighted_auc"] for v in VARIANTS]
        for row in rows.values()
    ])
    selected = int(gain[0].argmax())
    held_out = gain[1:, selected]
    accepted = bool(selected and held_out.min() > 0 and held_out.mean() >= .0003)
    if accepted:
        save(2, "transfer_audit", sample, test, np.mean(tests, axis=0)[:, selected])
        validate(2, OUT / "task2_transfer_audit.csv")
    report = {
        "cv": rows, "selected_on_first_split": VARIANTS[selected],
        "accepted": accepted, "weighted_auc_gains": gain.tolist(),
    }
    (OUT / "transfer_audit_cv.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

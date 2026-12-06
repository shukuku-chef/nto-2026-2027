"""Verify and calibrate the Colab reader probabilities from the official review data."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import KFold, StratifiedGroupKFold, StratifiedKFold

from review_evaluate import HERE, inputs, designs, stable_pred


def combine(design, raw, y, a, b):
    baseline = stable_pred(design, y, a, b)
    old, replica, _ = design
    reader = log_softmax(raw, axis=1).clip(-18, 0)
    # Calibrate the frozen reader independently before comparing any ensemble.
    new = LogisticRegression(C=.08, max_iter=1500).fit(reader[a], y[a]).predict_proba(reader[b])
    predictions = {"baseline": baseline, "reader_calibrated": new}
    for w in (.1, .2, .4):
        predictions[f"reader_mix_{w}"] = (1 - w) * baseline + w * new
    for w in (.6, 1.):
        augmented = np.column_stack([old, w * reader])
        paired = np.column_stack([replica, w * reader])
        fitted = LogisticRegression(C=.005, max_iter=3000).fit(
            np.vstack([augmented[a], paired[a]]), np.tile(y[a], 2)
        )
        probabilities = (fitted.predict_proba(augmented[b]) + fitted.predict_proba(paired[b])) / 2
        predictions[f"stack_mix_{w}"] = .50 * baseline + .50 * probabilities
    return predictions


def main(path, make_candidate):
    tr, te, sample = inputs(10)
    all_reviews = pd.concat([tr, te], ignore_index=True)
    design = designs(all_reviews)
    y = tr.topic.to_numpy()
    features = np.load(path, allow_pickle=False)
    np.testing.assert_array_equal(features["ids"], all_reviews.id)
    raw = features["detailed"]
    if not np.isfinite(raw).all():
        validation = features["validation"]
        finite = np.isfinite(raw[validation]).all(axis=1)
        if finite.any():
            idx = validation[finite]
            print("Pilot rubric accuracy:", accuracy_score(y[idx], raw[idx].argmax(axis=1)),
                  "examples:", len(idx))
        raise SystemExit("Full class logits are still missing.")
    order = np.argsort(tr.id.to_numpy())
    plans = {
        "group_rubrics": StratifiedGroupKFold(5, shuffle=True, random_state=93).split(
            tr, y, tr.rubrics.fillna("")
        ),
        "blocked_ids": ((order[a], order[b]) for a, b in KFold(5).split(order)),
        "new_random": StratifiedKFold(5, shuffle=True, random_state=537109).split(tr, y),
    }
    results = []
    for scheme, views in plans.items():
        for fold, (a, b) in enumerate(views):
            for name, probabilities in combine(design, raw, y, a, b).items():
                results.append(dict(scheme=scheme, fold=fold, name=name, n=len(b),
                                    hits=int(np.sum(probabilities.argmax(axis=1) == y[b])),
                                    log_loss=log_loss(y[b], probabilities)))
    scores = pd.DataFrame(results)
    scores.to_csv(HERE / "review14_cv.csv", index=False)
    group = scores.groupby(["name", "scheme"])[["hits", "n"]].sum()
    comparative = (group.hits / group.n).unstack(level="scheme")
    print(comparative.to_string())
    gains = comparative - comparative.loc["baseline"]
    stable = gains.drop(index=["baseline", "reader_calibrated"])
    accepted = stable.loc[(stable.min(axis=1) >= 0) & (stable.mean(axis=1) >= .0025)]
    if make_candidate and not accepted.empty:
        variant = accepted.mean(axis=1).idxmax()
        p = combine(design, raw, y, np.arange(len(tr)), np.arange(len(tr), len(all_reviews)))
        np.testing.assert_array_equal(te.id, sample.id)
        answer = sample.assign(topic=p[variant].argmax(axis=1))
        answer.to_csv(HERE / "task_10_review14.csv", index=False)
        print("Saved", variant)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("logits", type=Path)
    parser.add_argument("--submission", action="store_true")
    args = parser.parse_args()
    main(args.logits, args.submission)

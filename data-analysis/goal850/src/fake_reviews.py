"""Fit nonlinear residuals against probabilistic labels from each annotator."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "work/C/5"))
from mixture import mixture


def posterior(z, y, annotator, reference=None):
    p = z if reference is None else .70 * reference + .30 * z
    probs = []
    for responsibility in (1 - p, p):
        successes = np.bincount(annotator, responsibility * y)
        total = np.bincount(annotator, responsibility)
        pr = (successes + 2) / (total + 4)
        probs.append(np.where(y, pr[annotator], 1 - pr[annotator]))
    f0, f1 = probs
    return z * f1 / (z * f1 + (1 - z) * f0)


def predict(training, validation):
    both = pd.concat([training, validation], ignore_index=True)
    n = len(training)
    score = np.clip(mixture(training, both, 2), -8, 8)
    y = training.fake.to_numpy()
    _, annotator = np.unique(training.annotator_id, return_inverse=True)
    baseline = expit(score[:n])
    x = both.drop(columns=["fake", "id", "annotator_id"])
    x = pd.get_dummies(x, columns=["category"], dtype=float).assign(baseline=score)
    current = baseline.copy()
    for _ in range(3):
        labels = posterior(current, y, annotator, reference=baseline)
        # A gentle residual update preserves the conditional structure identified by the mixture.
        model = HistGradientBoostingRegressor(
            max_iter=110, learning_rate=.055, max_leaf_nodes=11, min_samples_leaf=85,
            l2_regularization=7., early_stopping=False, random_state=1784
        ).fit(x.iloc[:n], labels - baseline)
        current = np.clip(baseline + .7 * model.predict(x.iloc[:n]), .0003, .9997)
    reference = expit(score[n:])
    residual = model.predict(x.iloc[n:])
    yield "mixture", score[n:]
    for w in (.15, .30, .60):
        yield f"EM residual {w}", logit(np.clip(reference + w * residual, .0003, .9997))


if __name__ == "__main__":
    train = pd.read_csv(ROOT / "data/5/train.csv")
    folds = [
        (f"seed {seed}", StratifiedKFold(4, shuffle=True, random_state=seed).split(
            train, train.annotator_id + train.fake.astype(str)
        ))
        for seed in (17, 55109, 19067)
    ]
    people = train.annotator_id.to_numpy()
    folds.append(("leave annotator out", ((np.flatnonzero(people != g), np.flatnonzero(people == g))
                    for g in np.unique(people) if g != "A07")))
    result = []
    for scheme, views in folds:
        for idx, (a, b) in enumerate(views):
            valid = train.iloc[b]
            use = ~valid.annotator_id.isin(["A03", "A07"])
            y = valid.fake.to_numpy()[use]
            if scheme == "leave annotator out":
                use = np.ones(len(valid), bool)
                y = 1 - valid.fake.to_numpy() if valid.annotator_id.iloc[0] == "A03" else valid.fake.to_numpy()
            for name, score in predict(train.iloc[a], valid):
                result.append(dict(scheme=scheme, fold=idx, model=name, auc=roc_auc_score(y, score[use])))
    scores = pd.DataFrame(result)
    scores.to_csv(HERE / "fake_reviews_cv.csv", index=False)
    print(scores.pivot_table(index="model", columns="scheme", values="auc").to_string())

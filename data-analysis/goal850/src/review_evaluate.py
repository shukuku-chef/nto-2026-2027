"""Compare independent encoder evidence with the accepted review stack."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path("/home/ig/nto/AD/author")))
from review_pool_audit import designs
from review_prior import fit_structured
from reviews_stack import inputs


def stable_pred(design, y, a, b):
    old, replica, blocks = design
    base = LogisticRegression(C=.01, max_iter=3000).fit(old[a], y[a])
    paired = LogisticRegression(C=.005, max_iter=3000).fit(
        np.vstack([old[a], replica[a]]), np.tile(y[a], 2)
    )
    return (
        base.predict_proba(old[b]) + fit_structured(blocks, y, a, b, 600.)
        + .5 * (paired.predict_proba(old[b]) + paired.predict_proba(replica[b]))
    ) / 3


def e5_pred(features, y, a, b):
    e5_fields = [
        features["whole"], features["mean"], features["first"] * .6, features["last"] * .5,
    ]
    representations = np.column_stack(e5_fields)
    semantic = np.column_stack([features[k] for k in ("max_score", "relative_score", "whole_score")])
    scaler = StandardScaler().fit(semantic[a])
    keywords = np.clip(scaler.transform(semantic), -6, 6)
    dense = np.column_stack([representations, .08 * keywords])
    encoder = LogisticRegression(C=20, max_iter=2000).fit(dense[a], y[a])
    scores = LogisticRegression(C=.3, max_iter=1000).fit(keywords[a], y[a])
    return encoder.predict_proba(dense[b]), scores.predict_proba(keywords[b])


def evaluate():
    train, test, _ = inputs(10)
    joined = pd.concat([train, test], ignore_index=True)
    features = dict(np.load(HERE / "review_embeddings.npz", allow_pickle=False))
    np.testing.assert_array_equal(features["ids"], joined.id)
    design = designs(joined)
    y = train.topic.to_numpy()
    order = np.argsort(train.id.to_numpy())
    folds = {
        "random": StratifiedKFold(5, shuffle=True, random_state=537109).split(train, y),
        "rubrics": StratifiedGroupKFold(5, shuffle=True, random_state=93).split(
            train, y, train.rubrics.fillna("")
        ),
        "id_blocks": ((order[a], order[b]) for a, b in KFold(5).split(order)),
    }
    rows = []
    for scheme, views in folds.items():
        for fold, (a, b) in enumerate(views):
            incumbent = stable_pred(design, y, a, b)
            e5, prompt_scores = e5_pred(features, y, a, b)
            probabilities = {"stable": incumbent, "embedding": e5, "prompts": prompt_scores}
            top2 = np.partition(incumbent, -2, axis=1)[:, -2:]
            margin = top2[:, 1] - top2[:, 0]
            for weight in (.1, .2, .4):
                probabilities[f"equal route {weight}"] = (1 - weight) * incumbent + weight * e5
                strength = weight * np.clip(1 - margin[:, None] / .25, 0, 1)
                probabilities[f"uncertain route {weight}"] = (1 - strength) * incumbent + strength * e5
            for name, p in probabilities.items():
                p = p.astype(np.float64)
                p /= p.sum(axis=1, keepdims=True)
                rows.append(dict(scheme=scheme, fold=fold, variant=name, n=len(b),
                                 accuracy=accuracy_score(y[b], p.argmax(axis=1)), loss=log_loss(y[b], p)))
    scores = pd.DataFrame(rows)
    scores.to_csv(HERE / "review_e5_cv.csv", index=False)
    # Fold sizes can differ substantially on groups. Aggregate by numbers of rows.
    scores["hits"] = scores.n * scores.accuracy
    grouped = scores.groupby(["scheme", "variant"])[["n", "hits"]].sum()
    report = (grouped.hits / grouped.n).unstack(level=0)
    print(report.round(5).to_string())


if __name__ == "__main__":
    evaluate()

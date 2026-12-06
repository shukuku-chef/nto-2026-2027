"""Prepare a blind stratified review sample and score independent annotations."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path("/home/ig/nto/AD/author")))
from review_pool_audit import designs
from review_prior import fit_structured
from reviews_stack import inputs


def main():
    train, test, _ = inputs(10)
    labels = train.topic.to_numpy()
    old, replica, blocks = designs(pd.concat([train, test], ignore_index=True))
    splits = StratifiedGroupKFold(5, shuffle=True, random_state=93).split(
        train, labels, train.rubrics.fillna("")
    )
    oof = np.empty((len(train), 6))
    for a, b in splits:
        base = LogisticRegression(C=.01, max_iter=3000).fit(old[a], labels[a])
        paired = LogisticRegression(C=.005, max_iter=3000).fit(
            np.vstack([old[a], replica[a]]), np.tile(labels[a], 2)
        )
        oof[b] = (
            base.predict_proba(old[b])
            + fit_structured(blocks, labels, a, b, 600.)
            + .5 * (paired.predict_proba(old[b]) + paired.predict_proba(replica[b]))
        ) / 3
    best_two = np.partition(oof, -2, axis=1)[:, -2:]
    margin = best_two[:, 1] - best_two[:, 0]
    audit = train[["id", "text"]].copy()
    audit["margin"] = margin
    audit["bucket"] = pd.cut(margin, [-1, .08, .20, .45, 1], labels=False)
    rows = audit.groupby("bucket", group_keys=False).sample(n=25, random_state=8659)
    rows = rows.sample(frac=1, random_state=8330).reset_index(drop=True)
    rows[["id", "text"]].to_csv(HERE / "review_blind.csv", index=False)
    result = audit.drop(columns="text").assign(truth=labels, stable=oof.argmax(axis=1))
    result["selected"] = result.id.isin(rows.id)
    result.to_csv(HERE / "review_audit_truth.csv", index=False)


if __name__ == "__main__":
    main()

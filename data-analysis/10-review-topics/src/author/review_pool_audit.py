"""Compare exchangeable expert dropout and bootstrap pooling to the stable stack."""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold, StratifiedGroupKFold, StratifiedKFold

from check_submission import validate
from review_prior import fit_structured
from reviews_stack import features, load
from solve import OUT, inputs, save


VARIANTS = ("stable", "bootstrap_pool", "family_dropout", "combined")
SEED = 30577


def designs(frame):
    x, _ = features(frame)
    old = np.column_stack([x[:, :6], load("k_q8e1"), x[:, 6:36], x[:, 42:48]])
    replica = old.copy()
    replica[:, 36:42] = load("k_q4bk")
    blocks = np.stack([*np.moveaxis(old.reshape(len(old), -1, 6), 1, 0),
                       load("k_q4bk")], axis=1)
    return old, replica, blocks


def predictions(design, y, a, b):
    old, replica, blocks = design
    base = LogisticRegression(C=.01, max_iter=3000).fit(old[a], y[a])
    structured = fit_structured(blocks, y, a, b, 600.)
    paired = LogisticRegression(C=.005, max_iter=3000).fit(
        np.vstack([old[a], replica[a]]), np.tile(y[a], 2)
    )
    stable = (base.predict_proba(old[b]) + structured +
              .5 * (paired.predict_proba(old[b]) + paired.predict_proba(replica[b]))) / 3

    rng = np.random.default_rng(SEED)
    bagged = []
    # Every member maintains the training class counts and changes the reviews sampled.
    class_rows = [a[y[a] == k] for k in range(6)]
    for _ in range(20):
        ix = np.concatenate([rng.choice(rows, len(rows)) for rows in class_rows])
        model = LogisticRegression(C=.005, max_iter=3000).fit(
            np.vstack([old[ix], replica[ix]]), np.tile(y[ix], 2)
        )
        bagged.append(.5 * (model.predict_proba(old[b]) + model.predict_proba(replica[b])))
    boot = .5 * (stable + np.mean(bagged, axis=0))

    # Hold out one model family at a time so no family can dominate every member.
    dropped = []
    for experts in ((0,), (1, 6, 8), (2, 4), (3, 5), (7,)):
        keep = np.delete(blocks, experts, axis=1)
        dropped.append(fit_structured(keep, y, a, b, 600.))
    dropout = .7 * stable + .3 * np.mean(dropped, axis=0)
    return np.stack([stable, boot, dropout, .5 * (boot + dropout)])


def main():
    train, test, sample = inputs(10)
    y = train.topic.to_numpy()
    n = len(y)
    design = designs(pd.concat([train, test], ignore_index=True))
    order = np.argsort(train.id.to_numpy())
    folds = {"1327": StratifiedKFold(5, shuffle=True, random_state=1327).split(train, y)}
    folds["id_blocks"] = ((order[a], order[b]) for a, b in KFold(5).split(order))
    for seed in (6547, 8161):
        folds[str(seed)] = StratifiedKFold(5, shuffle=True, random_state=seed).split(train, y)
    folds["rubrics"] = StratifiedGroupKFold(5, shuffle=True, random_state=93).split(
        train, y, train.rubrics.fillna("")
    )
    rows = {}
    for name, splits in folds.items():
        oof = np.empty((len(VARIANTS), n, 6))
        for a, b in splits:
            oof[:, b] = predictions(design, y, a, b)
        rows[name] = {
            variant: {
                "hits": int(np.count_nonzero(p.argmax(1) == y)),
                "accuracy": float((p.argmax(1) == y).mean()),
                "log_loss": log_loss(y, p),
                "net_hits": int(np.count_nonzero(p.argmax(1) == y) -
                                np.count_nonzero(oof[0].argmax(1) == y)),
            }
            for variant, p in zip(VARIANTS, oof)
        }
        print(name, {k: score["hits"] for k, score in rows[name].items()}, flush=True)
    gains = np.array([[r[v]["net_hits"] for v in VARIANTS] for r in rows.values()])
    selected = int(gains[0].argmax())
    held_out = gains[1:, selected]
    accepted = bool(selected and held_out.min() >= 0 and held_out.mean() >= 8)
    if accepted:
        p = predictions(design, y, np.arange(n), np.arange(n, n + len(test)))
        incumbent = pd.read_csv(OUT / "task10_stable.csv").set_index("id").loc[test.id].topic
        np.testing.assert_array_equal(p[0].argmax(1), incumbent)
        save(10, "pool_audit", sample, test, p[selected].argmax(1))
        validate(10, OUT / "task10_pool_audit.csv")
    report = {"cv": rows, "selected_on_first_split": VARIANTS[selected], "accepted": accepted}
    (OUT / "pool_audit_cv.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

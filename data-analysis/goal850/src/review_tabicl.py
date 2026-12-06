"""Check a nonlinear foundation-model stack on the existing review experts."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedKFold
from tabicl import TabICLClassifier

from review_evaluate import HERE, inputs, designs, stable_pred


def input_features(design):
    old, _, experts = design
    probabilities = softmax(experts, axis=2)
    votes = np.eye(6)[probabilities.argmax(2)].mean(1)
    return np.column_stack([old, votes, probabilities.std(1)])


def make_model(checkpoint, seed):
    return TabICLClassifier(n_estimators=4, batch_size=1, model_path=checkpoint, allow_auto_download=False,
                            device="cuda", n_jobs=2, random_state=seed, use_amp=True, verbose=False)


def main(checkpoint, standalone):
    train, test, sample = inputs(10)
    joined = pd.concat([train, test], ignore_index=True)
    design = designs(joined)
    x = input_features(design)
    y = train.topic.to_numpy()
    diagnostics, outcomes, test_probs = [], [], []
    folds = StratifiedKFold(5, shuffle=True, random_state=537109).split(train, y)
    for i, (a, b) in zip(range(3 if standalone else 2), folds):
        started = time.monotonic()
        model = make_model(checkpoint, 194837 + i)
        model.fit(x[a], y[a])
        np.testing.assert_array_equal(model.classes_, np.arange(6))
        proposed = model.predict_proba(x[b])
        reference = stable_pred(design, y, a, b)
        reference /= reference.sum(1, keepdims=True)
        hybrid = proposed.argmax(1) if standalone else (.75 * reference + .25 * proposed).argmax(1)
        old, new = reference.argmax(1) == y[b], hybrid == y[b]
        fixed, lost = int((new & ~old).sum()), int((old & ~new).sum())
        outcomes.append((fixed, lost))
        diagnostics.append(pd.DataFrame({"id": train.id.iloc[b], "topic": y[b], "accepted": reference.argmax(1),
                                         "tabicl": proposed.argmax(1), "combined": hybrid}))
        suffix = "_standalone" if standalone else ""
        pd.concat(diagnostics).to_csv(HERE / f"review_tabicl{suffix}_cv.csv", index=False)
        print("fold", i + 1, "baseline", old.sum(), "standalone", (proposed.argmax(1) == y[b]).sum(),
              "combined", new.sum(), "fixed", fixed, "lost", lost,
              "seconds", round(time.monotonic() - started, 1), flush=True)
        if not standalone and fixed - lost < 4:
            print("No material held-out improvement", flush=True)
            return
        if not standalone:
            test_probs.append(model.predict_proba(x[len(train):]))
    fixed, lost = np.sum(outcomes, axis=0).astype(int)
    p = binomtest(fixed, fixed + lost, .5, alternative="greater").pvalue
    print("paired totals", int(fixed), int(lost), "p", round(p, 6), flush=True)
    if standalone:
        if all(a > b for a, b in outcomes) and fixed - lost >= 16 and p < .125:
            model = make_model(checkpoint, 194837).fit(x[:len(train)], y)
            np.testing.assert_array_equal(sample.id, test.id)
            sample.assign(topic=model.predict(x[len(train):])).to_csv(
                HERE / "task_10_review_tabicl_standalone.csv", index=False)
        return
    if fixed - lost >= 16 and p < .125:
        p = stable_pred(design, y, np.arange(len(train)), np.arange(len(train), len(joined)))
        p /= p.sum(1, keepdims=True)
        np.testing.assert_array_equal(sample.id, test.id)
        sample.assign(topic=(.75 * p + .25 * np.mean(test_probs, axis=0)).argmax(1)).to_csv(
            HERE / "task_10_review_tabicl.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--standalone", action="store_true")
    args = parser.parse_args()
    main(args.checkpoint, args.standalone)

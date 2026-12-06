"""Measure how often the finalists can correct a submission on held-out posts."""
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
train = pd.read_csv(root / "data/train.csv")
labels = np.array(["contradicted", "not_stated", "supported"])
files = [root / "compact-run/compact-modern-dual",
         root / "strict-run-2/compact-modern-dual",
         root / "strict-meta/strict-views-2",
         root / "compact-run/tta-five-final"]
truth = pd.Categorical(train.label, categories=labels).codes
test_ids = pd.read_csv(root / "data/sample_submission.csv").id
predictions, tests = [], []
for stem in files:
    table = pd.read_csv(stem.with_suffix(".csv"))
    assert table.id.equals(test_ids)
    tests.append(table.label.to_numpy())
    with np.load(str(stem) + "-probs.npz") as scores:
        pred = scores["train"].argmax(1)
    assert pred.shape == truth.shape
    predictions.append(pred)
    correct, original = pred == truth, predictions[0] == truth
    print(stem.relative_to(root), "fixed", sum(correct & ~original),
          "regressed", sum(original & ~correct), "test_changes", sum(tests[0] != tests[-1]))
missed = ~(np.array(predictions) == truth).any(axis=0)
for label in labels:
    mask = train.label.eq(label)
    print(label, "missed_by_all", sum(mask & missed), "of", sum(mask))
# Even a selector with access to gold labels must miss these rows.
# Ignoring false positives makes the resulting macro-F1 bound optimistic.
counts = np.bincount(truth)
forced_errors = np.bincount(truth[missed], minlength=len(labels))
possible_tp = counts - forced_errors
print("OOF selection upper bound", 100 * np.mean(2 * possible_tp / (2 * possible_tp + forced_errors)))

"""Verify the frozen adapter holdout before using its test predictions."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import binomtest

from review_evaluate import HERE, inputs, designs, stable_pred


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("validation", type=Path)
    parser.add_argument("--test", type=Path)
    args = parser.parse_args()
    train, test, sample = inputs(10)
    y = train.topic.to_numpy()
    design = designs(pd.concat([train, test], ignore_index=True))
    audit = np.load(args.validation, allow_pickle=False)
    np.testing.assert_array_equal(audit["train_ids"], train.id)
    b = audit["validation"]
    a = np.setdiff1d(np.arange(len(y)), b)
    baseline = stable_pred(design, y, a, b)
    reader = softmax(audit["validation_logits"], axis=1)
    same = baseline.argmax(axis=1) == y[b]
    comparison = {"baseline": int(same.sum()), "adapter": int((reader.argmax(axis=1) == y[b]).sum())}
    fixed_weight = .20
    blended = (1 - fixed_weight) * baseline + fixed_weight * reader
    better = blended.argmax(axis=1) == y[b]
    comparison["combined"] = int(better.sum())
    comparison["fixed"] = int((better & ~same).sum())
    comparison["lost"] = int((same & ~better).sum())
    discordance = comparison["fixed"] + comparison["lost"]
    comparison["paired_p_value"] = binomtest(comparison["fixed"], discordance, .5, alternative="greater").pvalue if discordance else 1.
    print(comparison, flush=True)
    if args.test and comparison["combined"] >= comparison["baseline"] + 8 and comparison["paired_p_value"] < .125:
        raw = np.load(args.test, allow_pickle=False)
        np.testing.assert_array_equal(raw["test_ids"], sample.id)
        assert raw["logits"].shape == (len(sample), 6) and np.isfinite(raw["logits"]).all()
        candidate = softmax(raw["logits"], axis=1)
        confirm = stable_pred(design, y, np.arange(len(y)), np.arange(len(y), len(y) + len(test)))
        p = (1 - fixed_weight) * confirm + fixed_weight * candidate
        sample.assign(topic=p.argmax(axis=1)).to_csv(HERE / "task_10_review14_lora.csv", index=False)

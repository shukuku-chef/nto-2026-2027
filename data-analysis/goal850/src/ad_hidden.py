"""Replay adversarial ad-label omissions with fixed posting-time corrections."""
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from ad_timing import HERE, ROOT, contextual, fit_timing

import sys
SECOND = ROOT / "work/C/second"
sys.path.insert(0, str(SECOND))
from experiment import folds, scenario_masks


if __name__ == "__main__":
    train = pd.read_csv(ROOT / "data/9/train.csv")
    test = pd.read_csv(ROOT / "data/9/test.csv")
    features = contextual(pd.concat([train, test], ignore_index=True))
    groups = {"all": features.columns[~features.columns.str.startswith("clock_")], "all_clock": features.columns}
    scenarios = scenario_masks(train)
    scores = []
    for scheme, (a, b) in folds(train).items():
        for scenario, (risk, hide) in scenarios.items():
            y_train = train.is_ad.to_numpy()[a].copy()
            y_train[hide[a]] = 0
            heldout = pd.read_csv(SECOND / f"{scheme}_{scenario}.csv").set_index("id")
            np.testing.assert_array_equal(heldout.index, train.id.iloc[b])
            y, baseline = heldout.truth.to_numpy(), heldout.v3.to_numpy()
            ranks = rankdata(baseline) / (len(baseline) + 1)
            all_rows = np.ones(len(y), dtype=bool)
            matched = risk[b] & ((y == 0) | hide[b]) if scenario != "natural" else all_rows
            for name, columns in groups.items():
                score = fit_timing(features.loc[train.id.iloc[a], columns], y_train)(
                    features.loc[heldout.index, columns]
                )
                for scale in (.05, .10):
                    pred = expit(logit(ranks) + scale * score)
                    for segment, mask in (("all", all_rows), ("matched", matched)):
                        before = roc_auc_score(y[mask], baseline[mask])
                        after = roc_auc_score(y[mask], pred[mask])
                        scores.append(dict(scheme=scheme, scenario=scenario, segment=segment,
                                           model=name, scale=scale, baseline=before,
                                           challenger=after, delta=after - before))
    out = pd.DataFrame(scores)
    out.to_csv(HERE / "ad_hidden_cv.csv", index=False)
    print(out.pivot(index=["scheme", "scenario", "segment"], columns=["model", "scale"], values="delta").round(6))

"""Pair baseline and timing predictions while bootstrapping published channels."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def auc_draws(y, score, group, counts):
    order = np.argsort(score, kind="stable")
    atomic = counts[:, group[order]].astype(np.float64)
    starts = np.r_[0, 1 + np.flatnonzero(score[order][1:] != score[order][:-1])]
    w_pos = np.add.reduceat(atomic * y[order], starts, axis=1)
    w_neg = np.add.reduceat(atomic * (1 - y[order]), starts, axis=1)
    total = w_pos.sum(axis=1) * w_neg.sum(axis=1)
    numerator = (w_pos * (w_neg.cumsum(axis=1) - .5 * w_neg)).sum(axis=1)
    return np.divide(numerator, total, out=np.full(len(total), np.nan), where=total > 0)


if __name__ == "__main__":
    oof = pd.read_csv(HERE / "ad_timing_oof.csv.gz")
    channels = {v: k for k, v in enumerate(sorted(oof.channel.unique()))}
    rng = np.random.default_rng(72631)
    counts = rng.multinomial(len(channels), np.full(len(channels), 1 / len(channels)), size=2500)
    results = {}
    for scheme in ("original", "random_fresh", "thinned", "time", "symmetric_gap14"):
        folds = []
        for _, frame in oof[oof.scheme == scheme].groupby("fold"):
            group = frame.channel.map(channels).to_numpy()
            y = frame.label.to_numpy()
            base = auc_draws(y, frame.base.to_numpy(), group, counts)
            new = auc_draws(y, frame.candidate.to_numpy(), group, counts)
            folds.append(new - base)
        values = np.nanmean(folds, axis=0)
        results[scheme] = np.quantile(values[np.isfinite(values)], [.025, .5, .975]).tolist()
    (HERE / "ad_timing_ci.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))

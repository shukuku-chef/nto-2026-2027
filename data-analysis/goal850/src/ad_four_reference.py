"""Rebuild the accepted 91.80 advertising reference for new evaluations."""
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import GroupKFold

from ad14_evaluate import HERE
from ad_four_blend import NAME, VARIANTS, load_reader
from ad_learnt_reader import correction, design


def calibration_frames(benchmarks, metadata, forbidden):
    raw = load_reader(HERE / f"ad_completion_{NAME}_validation.npz")
    views = []
    for split, _, frame in benchmarks:
        if split != "random":
            continue
        early = frame.join(raw, how="inner").join(metadata[["text"]])
        available = (early.date < "2024-05-01").to_numpy() & ~early.index.isin(forbidden)
        views.append((early, design(early), available))
    assert len(views) == 3
    return views


def forecast(frame, calibration, hold_channels=False):
    prepared = design(frame)
    n = len(frame)
    residual = np.empty(n)

    def transfer(b, excluded):
        values = []
        for early, earlier, usable in calibration:
            allowed = usable & ~early.channel.isin(excluded)
            a = np.flatnonzero(allowed)
            _, estimated = correction(early, earlier, prepared, a, b)
            values.append(estimated)
        return np.mean(values, axis=0)

    if hold_channels:
        for _, b in GroupKFold(5).split(frame, groups=frame.channel):
            residual[b] = transfer(b, frame.channel.iloc[b].unique())
    else:
        residual = transfer(np.arange(n), ())
    w, v = VARIANTS["mixed .05"]
    old, traits = prepared
    return expit(old + w * residual + v * traits[:, 0])

"""Test a calibrated semantic correction on held-out channels and dates."""
import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from ad14_evaluate import HERE, ROOT, accepted_baselines, rank
from ad_uncertainty import auc_draws
from structural import signals


URL = re.compile(r"https?://|\bwww\.|\bt\.me/", re.IGNORECASE)
STRENGTHS = (.35, .70)


def design(frame):
    base = rank(frame.accepted)
    old = logit(base)
    semantic = np.clip(logit(rank(frame.raw)), -3.2, 3.2)
    by_channel = pd.Series(semantic, index=frame.index).groupby(frame.channel)
    center = by_channel.transform("sum").to_numpy() / (15 + by_channel.transform("size").to_numpy())
    cues = signals(frame)
    link = frame.text.fillna("").str.contains(URL).to_numpy()
    commerce = (cues[:, 0] + cues[:, 5] + cues[:, 7]) > .8
    native = (~link) & (~commerce)
    traits = np.column_stack([
        semantic, semantic - center, np.maximum(semantic - 1., 0.), np.minimum(semantic + 1., 0.),
        semantic * (4 * base * (1 - base)), semantic * native, semantic * commerce,
        semantic * (cues[:, 9] > 0), semantic * (cues[:, 38] < 5.3),
    ])
    return old, traits


def correction(train, design_train, design_valid, a, b):
    old_train, traits_train = design_train
    old_valid, traits_valid = design_valid
    x = np.column_stack([old_train[a] * 8, traits_train[a]])
    y = train.truth.to_numpy()[a]
    fit = LogisticRegression(C=.13, max_iter=500).fit(x, y)
    slope = float(8 * fit.coef_[0, 0])
    if not np.isfinite(slope) or slope <= .02:
        raise RuntimeError(f"Invalid fitted baseline slope: {slope}")
    return old_valid[b], np.clip((traits_valid[b] @ fit.coef_[0, 1:]) / slope, -.9, .9)


def main(path, report_path):
    raw = np.load(path, allow_pickle=False)
    score = pd.Series(raw["raw"], index=raw["ids"], name="raw")
    assert score.index.is_unique and np.isfinite(score).all()
    source = pd.read_csv(ROOT / "data/9/train.csv", usecols=["id", "text", "channel"]).set_index("id")
    manual = pd.read_csv(HERE / "ad_blind_audit.csv").set_index("id").rename(
        columns={"reader": "truth", "centre": "accepted"}
    ).join(source).join(score)
    assert manual.raw.notna().all()
    frames = {(split, scenario): frame.join(score, how="inner").join(source[["text"]])
              for split, scenario, frame in accepted_baselines()}
    features = {key: design(frame) for key, frame in frames.items()}
    manual_design = design(manual)
    channels = {name: j for j, name in enumerate(sorted(source.channel.unique()))}
    rng = np.random.default_rng(744703)
    resamples = rng.multinomial(len(channels), np.full(len(channels), 1. / len(channels)), size=1600)
    records, boot = [], {s: [] for s in STRENGTHS}

    def compare(frame, old, residual, split, scenario, rule):
        label = frame.truth.to_numpy()
        masks = {"all": np.ones(len(frame), dtype=bool)}
        if scenario in ("native", "direct"):
            masks["matched"] = (frame.type_at_risk & (frame.truth.eq(0) | frame.masked_positive)).to_numpy()
        for strength in STRENGTHS:
            pred = old + strength * residual
            for segment, use in masks.items():
                previous = roc_auc_score(label[use], old[use])
                after = roc_auc_score(label[use], pred[use])
                records.append(dict(rule=rule, split=split, scenario=scenario, segment=segment, strength=strength,
                                    rows=int(use.sum()), baseline=previous, result=after, gain=after - previous))
            if rule == "channel":
                group = frame.channel.map(channels).to_numpy()
                draws = auc_draws(label, pred, group, resamples) - auc_draws(label, old, group, resamples)
                boot[strength].append(draws)

    for (split, scenario), frame in frames.items():
        key = (split, scenario)
        eligible = ~frame.index.isin(manual.index)
        folds = GroupKFold(5).split(frame, frame.truth, frame.channel)
        combined = np.empty(len(frame))
        for a, b in folds:
            _, combined[b] = correction(frame, features[key], features[key], a[eligible[a]], b)
        compare(frame, features[key][0], combined, split, scenario, "channel")

    # Transfer parameters to a later period. For the manual audit use models from
    # the earlier period and exclude the independently judged items throughout.
    for scenario in ("natural", "native", "direct"):
        early_key, later_key = ("random", scenario), ("future", scenario)
        early, later = frames[early_key], frames[later_key]
        prior = (early.date < "2024-05-01") & ~early.index.isin(manual.index)
        a = np.flatnonzero(prior)
        b = np.arange(len(later))
        old, residual = correction(early, features[early_key], features[later_key], a, b)
        compare(later, old, residual, "future", scenario, "time")
        if scenario == "natural":
            old, residual = correction(early, features[early_key], manual_design, a, np.arange(len(manual)))
            compare(manual, old, residual, "manual", "unmasked", "audit")

    results = pd.DataFrame(records)
    results.to_csv(report_path, index=False)
    table = results.pivot(index=["rule", "split", "scenario", "segment"], columns="strength", values="gain")
    print(table.round(6).to_string())
    lower = pd.Series({s: np.nanquantile(np.nanmean(draws, axis=0), .10) for s, draws in boot.items()})
    print("channel 10th percentile", lower.round(6).to_dict())
    broad = table.xs("all", level="segment").drop("audit", level="rule")
    matched = table.xs("matched", level="segment")
    audit = table.xs("audit", level="rule").iloc[0]
    eligible = (broad.min() >= -.001) & (broad.mean() >= .003) & (matched.mean() >= .004) & (audit >= 0) & (lower >= 0)
    if eligible.any():
        print("Validated learned residual strength", broad.mean()[eligible].idxmax())
    else:
        print("Validation threshold not met")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reader_validation", type=Path)
    parser.add_argument("--report", type=Path, default=HERE / "ad_learnt_reader_cv.csv")
    parsed = parser.parse_args()
    main(parsed.reader_validation, parsed.report)

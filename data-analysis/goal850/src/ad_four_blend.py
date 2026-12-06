"""Validate one balanced 4B advertising blend against the accepted scores."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from ad14_evaluate import HERE, ROOT, accepted_baselines
from ad_learnt_reader import correction, design
from ad_uncertainty import auc_draws


NAME = "qwen3-4b-instruct-2507-bnb-4bit"
VARIANTS = {"learned": (.35, 0.), "mixed .05": (.35, .05), "mixed .08": (.35, .08), "flat": (0., .23)}


def load_reader(path):
    raw = np.load(path, allow_pickle=False)
    p = pd.Series(raw["raw"], index=raw["ids"], name="raw")
    assert p.index.is_unique and np.isfinite(p).all()
    return p


def main(test_scores):
    raw = load_reader(HERE / f"ad_completion_{NAME}_validation.npz")
    posts = pd.read_csv(ROOT / "data/9/train.csv", usecols=["id", "text", "channel"]).set_index("id")
    first = pd.read_csv(HERE / "ad_blind_audit.csv").set_index("id").rename(
        columns={"reader": "truth", "centre": "accepted"}).join(posts).join(raw)
    second = pd.read_csv(HERE / f"ad_editorial_{NAME}_scores.csv").set_index("id").join(posts)
    heldout = first.index.union(second.index)
    verification = {"first": first, "second": second}
    frames = {(split, scenario): v.join(raw, how="inner").join(posts[["text"]])
              for split, scenario, v in accepted_baselines()}
    features = {key: design(frame) for key, frame in frames.items()}
    channel_ids = {name: j for j, name in enumerate(sorted(posts.channel.unique()))}
    rng = np.random.default_rng(744703)
    counts = rng.multinomial(len(channel_ids), np.full(len(channel_ids), 1 / len(channel_ids)), size=1600)
    results = []
    uncertainty = {label: [] for label in VARIANTS}

    def blended(prepared, residual):
        old, traits = prepared
        return {key: old + w * residual + v * traits[:, 0] for key, (w, v) in VARIANTS.items()}

    def measure(case, segment, frame, prepared, residual, truth, use):
        old = prepared[0]
        baseline = roc_auc_score(truth[use], old[use])
        bootstrap = case.startswith("channels") and segment == "all"
        if bootstrap:
            groups = frame.channel.map(channel_ids).to_numpy()
            anchor = auc_draws(truth, old, groups, counts)
        for key, pred in blended(prepared, residual).items():
            auc = roc_auc_score(truth[use], pred[use])
            results.append(dict(case=case, segment=segment, variant=key, n=int(use.sum()), before=baseline,
                                after=auc, gain=auc - baseline))
            if bootstrap:
                uncertainty[key].append(auc_draws(truth, pred, groups, counts) - anchor)

    def compare(case, frame, prepared, residual):
        y = frame.truth.to_numpy()
        measure(case, "all", frame, prepared, residual, y, np.ones(len(frame), dtype=bool))
        if not case.endswith("natural"):
            matched = (frame.type_at_risk & (frame.truth.eq(0) | frame.masked_positive)).to_numpy()
            measure(case, "matched", frame, prepared, residual, y, matched)

    for (split, scenario), frame in frames.items():
        key = (split, scenario)
        prepared = features[key]
        independent = ~frame.index.isin(heldout)
        residual = np.empty(len(frame))
        for a, b in GroupKFold(5).split(frame, frame.truth, frame.channel):
            _, residual[b] = correction(frame, prepared, prepared, a[independent[a]], b)
        compare(f"channels {split} {scenario}", frame, prepared, residual)

    def transfer(frame_features):
        residuals = []
        b = np.arange(len(frame_features[0]))
        for scenario in ("natural", "native", "direct"):
            key = ("random", scenario)
            early = frames[key]
            eligible = (early.date < "2024-05-01").to_numpy() & ~early.index.isin(heldout)
            a = np.flatnonzero(eligible)
            _, residual = correction(early, features[key], frame_features, a, b)
            residuals.append(residual)
        return np.mean(residuals, axis=0)

    for scenario in ("natural", "native", "direct"):
        key = ("future", scenario)
        compare(f"time future {scenario}", frames[key], features[key], transfer(features[key]))

    for label, frame in verification.items():
        prepared = design(frame)
        residual = transfer(prepared)
        if label == "first":
            measure(label, "human", frame, prepared, residual, frame.truth.to_numpy(), np.ones(len(frame), bool))
        else:
            y = frame.judge.to_numpy()
            measure(label, "human", frame, prepared, residual, y > 0, y != 0)
            measure(label, "marked", frame, prepared, residual, frame.is_ad.to_numpy(), np.ones(len(frame), bool))

    report = pd.DataFrame(results)
    report.to_csv(HERE / "ad_four_blend_cv.csv", index=False)
    table = report.pivot(index=["case", "segment"], columns="variant", values="gain")
    print(table.round(6).to_string())
    lower = pd.Series({k: np.nanquantile(np.nanmean(v, axis=0), .10) for k, v in uncertainty.items()})
    print("channel 10th percentile", lower.round(6).to_dict())
    broad = table.xs("all", level="segment")
    matched = table.xs("matched", level="segment")
    human = table.xs("human", level="segment")
    selected = ((broad.min() >= -.001) & (broad.mean() >= .0015) & (lower >= 0) & (matched.mean() >= -.001)
                & (human.loc["first"] >= .003) & (human.loc["second"] >= .01) & (table.loc[("second", "marked")] >= 0))
    if not selected.any():
        print("Validation threshold not met")
        return
    best = broad.mean().loc[selected].idxmax()
    print("Validated", best, flush=True)
    if test_scores is None:
        return
    test = pd.read_csv(ROOT / "data/9/test.csv", usecols=["id", "text", "channel"]).set_index("id")
    candidate = pd.read_csv(HERE / "task_09_centre.csv").set_index("id")
    np.testing.assert_array_equal(candidate.index, test.index)
    test_reader = load_reader(test_scores)
    np.testing.assert_array_equal(test_reader.index, test.index)
    test_frame = test.join(candidate.rename(columns={"is_ad": "accepted"})).join(test_reader)
    prepared = design(test_frame)
    forecast = blended(prepared, transfer(prepared))[best]
    assert np.isfinite(forecast).all()
    candidate.assign(is_ad=expit(forecast)).to_csv(HERE / "task_09_full_answers_blend.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-scores", type=Path)
    main(parser.parse_args().test_scores)

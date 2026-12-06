"""Augment the missing-label model with independent language-model evidence."""
import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from ad14_evaluate import HERE, ROOT, accepted_baselines, rank
from ad_four_blend import NAME, load_reader
from ad_four_reference import calibration_frames, forecast
from ad_uncertainty import auc_draws
from experiment import folds, scenario_masks
from structural import fit_pu, score_pu


def views(training, validation):
    reference = np.sort(training)

    def transform(raw):
        left = np.searchsorted(reference, raw, side="left")
        right = np.searchsorted(reference, raw, side="right")
        percentile = (1 + .5 * (left + right)) / (len(reference) + 2)
        s = np.clip(logit(percentile), -3.2, 3.2)
        return .55 * np.column_stack([s, np.maximum(s - 1.2, 0), np.minimum(s + 1.2, 0)])

    return transform(training), transform(validation)


def predict(training, holdout, training_raw, holdout_raw):
    x, q = views(training_raw, holdout_raw)
    model = fit_pu(training, reader=x)
    semantic, marking = score_pu(model, holdout, reader=q)
    return semantic, semantic * (1 - marking)


def variations(original, scores):
    old = logit(rank(original))
    result = {"baseline": old}
    for kind, prediction in zip(("text", "unmarked"), scores, strict=True):
        delta = np.clip(logit(rank(prediction)), -3.2, 3.2)
        result[f"{kind} .12"] = old + .12 * delta
        result[f"{kind} .24"] = old + .24 * delta
    return result


def main(path, report_path, rebase=False, test_scores=None):
    train = pd.read_csv(ROOT / "data/9/train.csv")
    archive = np.load(path, allow_pickle=False)
    np.testing.assert_array_equal(archive["ids"], train.id)
    reader = archive["raw"]
    assert np.isfinite(reader).all()
    channels = {name: j for j, name in enumerate(sorted(train.channel.unique()))}
    rng = np.random.default_rng(744703)
    resamples = rng.multinomial(len(channels), np.full(len(channels), 1. / len(channels)), size=1600)
    benchmarks = folds(train)
    masks = scenario_masks(train)
    published = list(accepted_baselines())
    audit = pd.read_csv(HERE / "ad_blind_audit.csv").set_index("id")
    controls = None
    calibrated = None
    excluded = audit.index
    if rebase:
        controls = pd.read_csv(HERE / f"ad_editorial_{NAME}_scores.csv").set_index("id")
        excluded = excluded.union(controls.index)
        metadata = train.set_index("id")[["text", "channel"]]
        full_raw = pd.Series(reader, index=train.id, name="raw")
        calibrated = calibration_frames(published, metadata, excluded)
    rows, bootstrap = [], {}

    def measure(split, scenario, frame, selected, groups, old, pred):
        values = variations(old, pred)
        y = frame.to_numpy()
        anchor = auc_draws(y, values["baseline"], groups, resamples) if groups is not None else None
        for label, p in values.items():
            if label != "baseline" and anchor is not None:
                diff = auc_draws(y, p, groups, resamples) - anchor
                bootstrap.setdefault(label, []).append(diff)
            for kind, use in selected.items():
                rows.append(dict(split=split, scenario=scenario, segment=kind, variant=label,
                                 auc=roc_auc_score(y[use], p[use])))

    for split, scenario, frame in published:
        start = time.monotonic()
        a, b = benchmarks[split]
        learning = train.iloc[a].copy()
        learning.loc[masks[scenario][1][a], "is_ad"] = 0
        np.testing.assert_array_equal(frame.index, train.id.iloc[b])
        group = frame.channel.map(channels).to_numpy()
        selected = {"all": np.ones(len(b), dtype=bool)}
        if scenario != "natural":
            selected["matched"] = (frame.type_at_risk & (frame.truth.eq(0) | frame.masked_positive)).to_numpy()
        pred = predict(learning, train.iloc[b], reader[a], reader[b])
        old = frame.accepted
        if calibrated is not None:
            scored = frame.join(metadata[["text"]]).join(full_raw)
            old = forecast(scored, calibrated, hold_channels=split == "random")
        measure(split, scenario, frame.truth, selected, group, old, pred)
        print(split, scenario, "seconds", round(time.monotonic() - start, 1), flush=True)

    aligned = pd.Series(np.arange(len(train)), index=train.id)
    keep = ~train.id.isin(excluded).to_numpy()
    b = aligned.loc[audit.index].to_numpy()
    pred = predict(train.loc[keep], train.iloc[b], reader[keep], reader[b])
    old = audit.centre
    if calibrated is not None:
        scored = audit.rename(columns={"centre": "accepted"}).join(metadata).join(full_raw)
        old = forecast(scored, calibrated)
    measure("manual", "unmasked", audit.reader, {"all": np.ones(len(b), bool)}, None, old, pred)
    if controls is not None:
        b = aligned.loc[controls.index].to_numpy()
        pred = predict(train.loc[keep], train.iloc[b], reader[keep], reader[b])
        scored = controls.drop(columns="raw").join(metadata).join(full_raw)
        old = forecast(scored, calibrated)
        measure("independent", "unmasked", controls.judge.gt(0), {"all": controls.judge.ne(0).to_numpy()},
                None, old, pred)
    results = pd.DataFrame(rows)
    results.to_csv(report_path, index=False)
    table = results.pivot(index=["split", "scenario", "segment"], columns="variant", values="auc")
    gains = table.drop(columns="baseline").sub(table.baseline, axis=0)
    print(gains.round(6).to_string())
    lower = pd.Series({k: np.nanquantile(np.nanmean(v, axis=0), .10) for k, v in bootstrap.items()})
    print("channel 10th percentile", lower.round(6).to_dict())
    separate = ["manual", "independent"] if rebase else ["manual"]
    all_cases = gains.xs("all", level="segment").drop(separate, level="split")
    matched = gains.xs("matched", level="segment")
    manual = gains.xs("manual", level="split").iloc[0]
    if rebase:
        independent = gains.xs("independent", level="split").iloc[0]
        selected = ((all_cases.min() >= -.001) & (all_cases.mean() >= .002) & (matched.mean() >= -.002)
                    & (manual >= .002) & (independent >= .01) & (lower >= 0))
    else:
        selected = ((all_cases.min() >= -.001) & (all_cases.mean() >= .003) & (matched.mean() >= .004)
                    & (manual >= 0) & (lower >= 0))
    if selected.any():
        choice = all_cases.mean()[selected].idxmax()
        print("Validated", choice)
        if rebase and test_scores is not None:
            test = pd.read_csv(ROOT / "data/9/test.csv")
            raw_test = load_reader(test_scores)
            base = pd.read_csv(HERE / "task_09_full_answers_blend.csv")
            np.testing.assert_array_equal(raw_test.index, test.id)
            np.testing.assert_array_equal(base.id, test.id)
            pred = predict(train, test, reader, raw_test.to_numpy())
            base.assign(is_ad=expit(variations(base.is_ad, pred)[choice])).to_csv(
                HERE / "task_09_pu_four.csv", index=False)
    else:
        print("Validation threshold not met")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("training_reader", type=Path)
    parser.add_argument("--report", type=Path, default=HERE / "ad_pu_reader_cv.csv")
    parser.add_argument("--accepted-four", action="store_true")
    parser.add_argument("--test-scores", type=Path)
    arguments = parser.parse_args()
    main(arguments.training_reader, arguments.report, arguments.accepted_four, arguments.test_scores)

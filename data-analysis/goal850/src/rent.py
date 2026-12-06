"""Fit the posterior for a repeated listing, explicitly accounting for rounding."""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work/A/4"))
from cold_start import fit, apply, identity, train, test


def posterior(training, validation, state, family, shrink):
    baseline = apply(validation, state)
    observed = training.assign(unit=pd.MultiIndex.from_frame(training[identity]).to_flat_index())
    query = validation.assign(unit=pd.MultiIndex.from_frame(validation[identity]).to_flat_index())
    groups = {key: block for key, block in observed.groupby("unit", sort=False)}
    slope = state["slope"]
    unit_adjusted = np.log(observed.price) - slope * observed.month
    counts = observed.groupby("unit").price.transform("size")
    residual = unit_adjusted - unit_adjusted.groupby(observed.unit).transform("mean")
    noise = np.sqrt((residual**2).sum() / np.sum(1 - 1 / counts))
    # The latent apartment intercept varies considerably even given the full listing.
    # A marginal scale of 0.22 is the order of the v3 cold residuals.
    grid = np.linspace(-.20, .20, 1001)

    def cdf(x):
        if family == "normal":
            return ndtr(x / noise)
        if family == "uniform":
            return np.clip(.5 + x / (2 * np.sqrt(3) * noise), 0, 1)
        # A small normal component accommodates the tail beyond a uniform fluctuation.
        bounded = np.clip(.5 + x / (2 * np.sqrt(3) * noise), 0, 1)
        return .95 * bounded + .05 * ndtr(x / (1.3 * noise))

    predicted = baseline.astype(float).copy()
    for key, positions in query.groupby("unit", sort=False).indices.items():
        if key not in groups:
            continue
        history = groups[key]
        log_month = slope * history.month.to_numpy()
        centre = np.mean(np.log(history.price.to_numpy()) - log_month)
        support = centre + grid
        lower = np.log(history.price.to_numpy() - 250) - log_month
        upper = np.log(history.price.to_numpy() + 250) - log_month
        likelihood = cdf(upper[:, None] - support) - cdf(lower[:, None] - support)
        weight = np.prod(np.maximum(1e-14, likelihood), axis=0)
        if shrink:
            from cold_inference import design
            row = validation.iloc[positions[:1]]
            building = state["model"].predict(design(row, state))[0] + .75 * np.log(row.area_m2.iloc[0] / 50)
            weight *= np.exp(-.5 * ((support - building) / .22)**2)
        weight /= weight.sum()
        for i in positions:
            p = np.exp(support + slope * query.month.iloc[i])
            # The Bayes action for MAPE is the predictive median with mass scaled by 1/price.
            low = int(np.floor(np.quantile(p, .005) / 500)) * 500
            high = int(np.ceil(np.quantile(p, .995) / 500)) * 500
            possible = np.arange(max(500, low - 3000), high + 3500, 500)
            upper = np.log(possible + 250)[:, None] - np.log(p)
            lower = np.log(possible - 250)[:, None] - np.log(p)
            mass = ((cdf(upper) - cdf(lower)) @ weight) / possible
            predicted[i] = possible[np.searchsorted(np.cumsum(mass), mass.sum() / 2)]
    return predicted


def main():
    rows = []
    for cutoff in (6, 8, 9, 10, 12, 14, 15, 16):
        a = train.loc[train.month <= cutoff]
        b = train.loc[train.month.between(cutoff + 1, min(cutoff + 6, 18))]
        state = fit(a, "ridge=25")
        forecasts = {"A_4_v3": apply(b, state)}
        for family in ("normal", "uniform", "contaminated"):
            for shrink in (False, True):
                forecasts[family + (" prior" if shrink else "")] = posterior(a, b, state, family, shrink)
        for model, p in forecasts.items():
            rows.append(dict(cutoff=cutoff, model=model, entries=len(p),
                             mape=np.mean(np.abs(p / b.price.to_numpy() - 1)),
                             changes=np.count_nonzero(p != forecasts["A_4_v3"])))
    result = pd.DataFrame(rows)
    result.to_csv(Path(__file__).with_name("rent_cv.csv"), index=False)
    print(result.pivot(index="model", columns="cutoff", values="mape").to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", action="store_true")
    if parser.parse_args().submission:
        p = posterior(train, test, fit(train, "ridge=25"), "normal", False)
        reference = pd.read_csv(ROOT / "data/4/sample_submission.csv")
        np.testing.assert_array_equal(reference.listing_id, test.listing_id)
        reference.assign(price=p.astype(int)).to_csv(
            Path(__file__).with_name("task_04_rounding.csv"), index=False
        )
    else:
        main()

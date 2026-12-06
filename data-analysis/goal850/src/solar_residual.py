"""Test whether measured production at nearby times helps beyond the panel model."""
from functools import partial

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold, KFold

from solar import ROOT, alternative, train


HERE = ROOT / "goal850"


def similarities(frame, signal):
    d = pd.to_datetime(frame.date).dt.dayofyear.to_numpy()
    site = frame.site_id.to_numpy()
    hour = frame.hour.to_numpy()
    day_delta = np.abs(d[:, None] - d)
    hour_delta = np.abs(hour[:, None] - hour)
    # Fractional disturbances vanish when the panel has no daylight contribution.
    fraction = signal / (.025 + .06 * signal) / 12
    amplitude = fraction[:, None] * fraction
    same = site[:, None] == site
    return np.stack([
        (day_delta == 0) * np.exp(-hour_delta / 4) * amplitude,
        (day_delta == 0) * same * amplitude,
        same * np.exp(-day_delta / 10) * amplitude,
        np.exp(-(day_delta + hour_delta / 12)) * amplitude,
    ])


def forecast(a, b):
    frame = pd.concat([a, b], ignore_index=True)
    base = alternative(a, frame, "lat")
    n = len(a)
    day = base[:n] > .025
    fitting = np.flatnonzero(day)
    scale = .025 + .06 * base
    error = (a.energy_kwh.to_numpy() - base[:n]) / scale[:n]
    y = np.clip(error[day], -3, 3)
    matrices = similarities(frame, base)
    sample = matrices[:, fitting][:, :, fitting]
    # Site efficiency is already estimated in the physics fit, so do not estimate a second intercept.
    noise = (.8 + .2 * base[fitting] / (.1 + base[fitting])) ** 2

    def covariance(parameter):
        return np.einsum("i,ijk->jk", parameter[1:], sample) + np.diag(parameter[0] * noise)

    def negative_log_likelihood(parameter):
        factor, lower = cho_factor(covariance(parameter), check_finite=False)
        weights = cho_solve((factor, lower), y, check_finite=False)
        return .5 * (y @ weights) + np.log(factor.diagonal()).sum()

    result = minimize(negative_log_likelihood, (.8, .01, .01, .01, .01), method="L-BFGS-B",
                      bounds=[(.4, 3), *((0., 1.),) * 4], options={"maxiter": 200})
    weight = cho_solve(cho_factor(covariance(result.x), check_finite=False), y, check_finite=False)
    cross = np.einsum("i,ijk->jk", result.x[1:], matrices[:, n:, fitting])
    change = scale[n:] * (cross @ weight)
    return base[n:], np.maximum(0, base[n:] + change), result.x


def main():
    temporal = pd.MultiIndex.from_frame(train[["date", "hour"]]).factorize()[0]
    plans = {f"random {seed}": partial(KFold(5, shuffle=True, random_state=seed).split, train)
             for seed in (1427, 5731)}
    plans["hour groups"] = partial(GroupKFold(5, shuffle=True, random_state=1063).split, train, groups=temporal)
    results = []
    for scheme, plan in plans.items():
        for fold, (a, b) in enumerate(plan()):
            previous, possible, variances = forecast(train.iloc[a], train.iloc[b])
            actual = train.energy_kwh.to_numpy()[b]
            results.append(dict(scheme=scheme, fold=fold, base=np.abs(actual - previous).mean(),
                                proposed=np.abs(actual - possible).mean(), **{
                                    name: value for name, value in zip(["noise", "date", "site_date", "site_season", "date_neighbors"], variances)
                                }))
        print(scheme, pd.DataFrame(results).query('scheme == @scheme').mean(numeric_only=True).round(6).to_dict(), flush=True)
    pd.DataFrame(results).to_csv(HERE / "solar_residual_cv.csv", index=False)


if __name__ == "__main__":
    main()

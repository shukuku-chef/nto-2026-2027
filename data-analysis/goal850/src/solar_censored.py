"""Fit the panel response under an observation model with a zero floor."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import log_ndtr
from sklearn.model_selection import GroupKFold

from solar import alternative, factors, train

HERE = Path(__file__).resolve().parent


def sun_fit(training, validation, hot, shrink):
    observed = training.energy_kwh.to_numpy()
    zero = observed == 0
    before, after = factors(training), factors(validation)
    state = {}
    alternative(training, training, "lat hot" if hot else "lat", state)
    physical = np.delete(state["parameters"], 3)
    if not hot:
        physical = np.r_[physical, 15.]
    initial = np.r_[physical, np.log(.024), np.log(.051)]
    bounds = [
        (165., 179.), (11.7, 12.3), (.38, .44), (.85, 1.4),
        (.50, .98), (.75, 2.5), (-.012, .008), *[(.55, 1.12)] * 6,
        ((0., 25.) if hot else (15., 15.)), (-5.7, -2.6), (-4.2, -2.4),
    ]

    def power(inputs, par):
        day, hour, cloud, temp, capacity, site = inputs
        latitude = np.deg2rad(56)
        declination = par[2] * np.cos(2 * np.pi * (day - par[0]) / 365)
        angle = (hour - par[1]) * np.pi / 12
        elevation = np.maximum(0., np.sin(latitude) * np.sin(declination)
                               + np.cos(latitude) * np.cos(declination) * np.cos(angle))
        heat = np.maximum(0., temp - par[13]) if hot else temp - 15
        return capacity * (elevation**par[3]) * (1 - par[4] * cloud**par[5]) * (1 + par[6] * heat) * par[7:13][site]

    def objective(par):
        signal = power(before, par)
        scale = np.hypot(np.exp(par[14]), np.exp(par[15]) * signal)
        z = (observed[~zero] - signal[~zero]) / scale[~zero]
        left = (.0005 - signal[zero]) / scale[zero]
        return (.5 * (z @ z) + np.log(scale[~zero]).sum() - log_ndtr(left).sum()
                + shrink * np.square((par[7:13] - np.mean(par[7:13])) / .1).sum())

    opt = minimize(objective, initial, bounds=bounds, method="L-BFGS-B",
                   options={"ftol": 1e-10, "maxiter": 300})
    return power(after, opt.x)


if __name__ == "__main__":
    data = []
    for scheme, groups in (("days", train.date), ("months", pd.to_datetime(train.date).dt.month)):
        for fold, (a, b) in enumerate(GroupKFold(5 if scheme == "days" else 6).split(train, groups=groups)):
            training, validation = train.iloc[a], train.iloc[b]
            reference = alternative(training, validation, "lat")
            for name, p in [
                ("A_1_v3", reference),
                ("censored linear", sun_fit(training, validation, False, 0)),
                ("censored hot", sun_fit(training, validation, True, 0)),
                ("censored partially pooled", sun_fit(training, validation, True, 1)),
            ]:
                data.append(dict(scheme=scheme, fold=fold, model=name,
                                 mae=np.abs(p - validation.energy_kwh).mean()))
    scores = pd.DataFrame(data)
    scores.to_csv(HERE / "solar_censored_cv.csv", index=False)
    print(scores.pivot_table(index="model", columns="scheme", values="mae").to_string())

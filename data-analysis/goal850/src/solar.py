"""Compare interval, cloud-transmission and temperature models on train only."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "work/A/1"))
from physical import alternative, train, test
from solve import estimate, factors


def fit_predict(training, validation, variant):
    observed = training.energy_kwh.to_numpy()
    inp = factors(training)
    target = factors(validation)
    lo = np.array([161, 11.6, 0.39, .85, .45, .6, -.008, *[.55] * 6, 0., -0.02])
    hi = np.array([183, 12.4, 0.43, 1.4, 1.5, 2.4, .002, *[1.1] * 6, 22., 0.02])
    start = np.array([172, 12, .409, 1.13, .75, 1.6, -.003, *[.8] * 6, 14., 0.])
    fixed_center = "fixed" in variant
    if fixed_center:
        start[:3] = 172, 12, np.deg2rad(23.44)
        lo[:3], hi[:3] = start[:3] - 1e-8, start[:3] + 1e-8
    if "fixed-index" in variant:
        start[3] = 1.15
        lo[3], hi[3] = 1.15 - 1e-8, 1.15 + 1e-8

    def forward(data, weather, p):
        day, hour, cloud, temp, capacity, site = data
        decl = p[2] * np.cos(2 * np.pi * (day - p[0]) / 365)
        latitude = np.deg2rad(56)
        offsets = np.linspace(-.5, .5, 9) if "hour" in variant else np.zeros(1)
        angle = (hour[:, None] + offsets - p[1]) * np.pi / 12
        sun = np.sin(latitude) * np.sin(decl)[:, None] + np.cos(latitude) * np.cos(decl)[:, None] * np.cos(angle)
        sky = np.maximum(0, sun).__pow__(p[3]).mean(axis=1)
        transmission = np.exp(-p[4] * cloud**p[5]) if "beer" in variant else 1 - p[4] * cloud**p[5]
        thermal = np.maximum(0, temp - p[13]) if "hot" in variant else temp - 15
        if "wind" in variant:
            thermal = thermal * (1 + p[14] * (weather - 3))
        return capacity * sky * transmission * (1 + p[6] * thermal) * p[7:13][site]

    wind = training.wind_ms.to_numpy()
    weights = .025 + .055 * np.maximum(.0, forward(inp, wind, start))
    for _ in range(3):
        fitted = least_squares(
            lambda p: (forward(inp, wind, p) - observed) / weights,
            start,
            bounds=(lo, hi),
            loss="soft_l1",
            max_nfev=100,
        )
        start = fitted.x
        weights = .025 + .055 * np.maximum(0., forward(inp, wind, start))
    return np.maximum(0, forward(target, validation.wind_ms.to_numpy(), start))


def predictions(training, validation):
    yield "A_1_v1", estimate(training, validation, "sun")
    yield "A_1_v3", alternative(training, validation, "lat")
    for name in ("hour", "hour hot", "hour fixed hot", "hour fixed fixed-index hot", "hour beer hot", "hour wind hot"):
        yield name, fit_predict(training, validation, name)
    yield "fixed-index hot", fit_predict(training, validation, "fixed-index hot")


def main():
    rows = []
    folds = [
        ("days", list(GroupKFold(5).split(train, groups=train.date))),
        ("months", list(GroupKFold(6).split(train, groups=pd.to_datetime(train.date).dt.month))),
    ]
    for scheme, splits in folds:
        for fold, (a, b) in enumerate(splits):
            training, validation = train.iloc[a], train.iloc[b]
            for name, pred in predictions(training, validation):
                rows.append(dict(scheme=scheme, fold=fold, model=name, rows=len(b),
                                 mae=float(np.abs(pred - validation.energy_kwh).mean())))
    table = pd.DataFrame(rows)
    table.to_csv(Path(__file__).with_name("solar_cv.csv"), index=False)
    print(table.pivot_table(index="model", columns="scheme", values="mae").to_string())


if __name__ == "__main__":
    main()

"""Test a weather-dependent volume adjustment on historical windows."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "work/B/7"))
from forecast import daily, rows, wape
from stress import fixed_pair

CITIES = ["Москва", "Тула", "Казань", "Екатеринбург"]
COLUMNS = ["temperature_2m_mean", "precipitation_sum", "precipitation_hours",
           "wind_speed_10m_max", "sunshine_duration"]


def weather_table():
    frames = []
    locations = json.loads((HERE / "coffee_weather_raw.json").read_text())
    assert len(locations) == len(CITIES)
    for location, city in zip(locations, CITIES):
        x = pd.DataFrame(location["daily"]).rename(columns={"time": "date"})
        x["date"] = pd.to_datetime(x.date)
        x["city"] = city
        frames.append(x)
    return pd.concat(frames, ignore_index=True)


def predict(training, validation, end):
    a = training.loc[training.open]
    b = validation.loc[validation.open]
    _, base_train = fixed_pair(training, a, end)
    _, base_valid = fixed_pair(training, validation, end)
    observed = np.log((a.revenue.to_numpy() + 300) / (base_train + 300))
    data = a[COLUMNS].to_numpy().copy()
    query = b[COLUMNS].to_numpy().copy()
    for v in (data, query):
        v[:, 1:3] = np.log1p(v[:, 1:3])
        v[:, 4] /= 3600
    valid = np.isfinite(data).all(axis=1)
    assert valid.all() and np.isfinite(query).all()
    scaler = StandardScaler().fit(data)
    data = scaler.transform(data)
    query = scaler.transform(query)
    forecasts = {"B_7_v1": base_valid}
    for cols, name in (([0, 1], "temp_rain"), (list(range(len(COLUMNS))), "weather")):
        # Weather is shared across stores; the number of store rows per day is limited evidence.
        n = a.groupby(["city", "date"]).shop_id.transform("size").to_numpy()
        estimator = Ridge(alpha=24, fit_intercept=False).fit(data[:, cols], observed, sample_weight=1 / n)
        fitted = estimator.predict(query[:, cols])
        for weight in (.35, .7, 1.):
            output = base_valid.copy()
            output[validation.open.to_numpy()] *= np.exp(np.clip(weight * fitted, -.12, .12))
            forecasts[f"{name}_{weight}"] = output
    return forecasts


if __name__ == "__main__":
    weather = weather_table()
    scores = []
    for cutoff, horizon in (("2026-08-30", 31), ("2026-09-02", 14), ("2026-09-09", 14),
                            ("2026-09-16", 14), ("2026-09-20", 10), ("2026-09-22", 8)):
        end = pd.Timestamp(cutoff)
        train = daily(rows[rows.date <= end]).merge(weather, on=["city", "date"], validate="many_to_one")
        # Retain row order because the saved forecast arrays follow the same grid.
        until = end + pd.Timedelta(horizon, "D")
        full = daily(rows[rows.date <= until]).merge(weather, on=["city", "date"], validate="many_to_one")
        validation = full.loc[full.date > end].copy()
        for variant, p in predict(train, validation, end).items():
            scores.append(dict(cutoff=cutoff, horizon=horizon, variant=variant,
                               wape=wape(validation.revenue, p)))
    scores = pd.DataFrame(scores)
    scores.to_csv(HERE / "coffee_weather_cv.csv", index=False)
    print(scores.pivot(index="variant", columns="cutoff", values="wape").to_string())

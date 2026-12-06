"""Fit nonlinear residuals for apartments absent from earlier listings."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

from rent import ROOT, Path, fit, apply, identity, train
from cold_inference import design

HERE = Path(__file__).resolve().parent


def compare(training, validation):
    state = fit(training, "ridge=25")
    keys = pd.MultiIndex.from_frame(training[identity]).to_flat_index()
    distinct = training.assign(unit=keys).drop_duplicates("unit").copy()
    target = distinct.unit.map(state["levels"]).to_numpy()
    seen = pd.MultiIndex.from_frame(validation[identity]).to_flat_index().isin(state["levels"].index)
    incumbent = apply(validation, state)
    if seen.all():
        return {"A_4_v3": incumbent}, seen
    cold = validation.loc[~seen].copy()

    def population(df):
        return state["model"].predict(design(df, state)) + .75 * np.log(df.area_m2.to_numpy() / 50)

    columns = ["district", "renovation"]
    levels = ["floor", "floors_total", "year_built", "metro_min", "rooms", "area_m2", "balcony"]
    enc = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), columns),
        ("num", StandardScaler(), levels),
    ])
    x, q = enc.fit_transform(distinct), enc.transform(cold)
    residual = target - population(distinct)
    reports = {"A_4_v3": incumbent}
    for name, model in {
        "boost": HistGradientBoostingRegressor(loss="absolute_error", max_leaf_nodes=8, min_samples_leaf=65,
                                              learning_rate=.055, max_iter=110, l2_regularization=7,
                                              early_stopping=False, random_state=39),
        "kernel": SVR(kernel="rbf", C=.12, epsilon=.08, gamma="scale"),
    }.items():
        model.fit(x, residual)
        fitted = model.predict(q)
        noise = residual - model.predict(x)
        for weight in (.25, .6, 1.):
            correction = weight * fitted
            point = (population(cold) + correction + cold.month.to_numpy() * state["slope"]
                     - (1 - weight) * np.var(residual) - weight * np.var(noise))
            prediction = incumbent.copy()
            prediction[~seen] = (np.exp(point) / 500).round() * 500
            reports[f"{name}_{weight}"] = prediction
    return reports, seen


if __name__ == "__main__":
    records = []
    for month in (6, 8, 9, 10, 12, 14, 15, 16, 17):
        old = train.loc[train.month <= month]
        validation = train.loc[train.month.between(month + 1, min(month + 6, 18))]
        candidates, seen = compare(old, validation)
        actual = validation.price.to_numpy()
        for name, price in candidates.items():
            relative = np.abs(price / actual - 1)
            records.append(dict(cutoff=month, model=name, cold_rows=int((~seen).sum()),
                                mape=float(relative.mean()), cold_mape=float(relative[~seen].mean())))
    table = pd.DataFrame(records)
    table.to_csv(HERE / "rent_cold_cv.csv", index=False)
    print(table.pivot(index="model", columns="cutoff", values="cold_mape").round(5).to_string())

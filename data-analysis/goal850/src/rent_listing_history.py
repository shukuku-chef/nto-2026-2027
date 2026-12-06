"""Check whether reposting cadence carries price information for unseen apartments."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from rent import ROOT, Path, fit, apply, identity, train
from cold_inference import design

HERE = Path(__file__).resolve().parent


def build(panel):
    p = panel.assign(unit=pd.MultiIndex.from_frame(panel[identity]).to_flat_index())
    stats = p.groupby("unit").month.agg(["size", "min", "max", "mean", "std"]).fillna(0)
    stats["log_count"] = np.log(stats["size"])
    stats["range"] = stats["max"] - stats["min"]
    stats["month_std"] = stats["std"] / 6
    stats["early"] = (stats["min"] <= 4).astype(float)
    stats["late"] = (stats["max"] >= p.month.max() - 3).astype(float)
    stats["cadence"] = stats["range"] / np.maximum(1, stats["size"] - 1)
    return p, stats[["log_count", "range", "month_std", "early", "late", "cadence"]]


def predict(old, validation):
    state = fit(old, "ridge=25")
    panel, history = build(pd.concat([old, validation], ignore_index=True))
    a, b = panel.iloc[:len(old)].drop_duplicates("unit"), panel.iloc[len(old):]
    cold = ~b.unit.isin(a.unit).to_numpy()
    baseline = apply(b, state)
    part = b.loc[cold]
    carry = b.loc[cold, "unit"]

    def population(df):
        return state["model"].predict(design(df, state)) + .75 * np.log(df.area_m2.to_numpy() / 50)

    y = a.unit.map(state["levels"]).to_numpy() - population(a)
    x = history.reindex(a.unit).to_numpy()
    q = history.reindex(carry).to_numpy()
    scale = StandardScaler().fit(x)
    scores = {"A_4_v3": baseline}
    for penalty in (35, 120):
        model = Ridge(alpha=penalty, fit_intercept=False).fit(scale.transform(x), y)
        fitted = model.predict(scale.transform(q))
        for weight in (.5, 1.):
            estimate = baseline.copy()
            level = population(part) + state["slope"] * part.month.to_numpy() + state["bias"] + weight * fitted
            estimate[cold] = (np.exp(level) / 500).round() * 500
            scores[f"history_{penalty}_{weight}"] = estimate
    return scores, cold


if __name__ == "__main__":
    records = []
    for month in (6, 8, 9, 10, 12, 14, 15, 16, 17):
        old = train.loc[train.month <= month]
        validation = train.loc[train.month.between(month + 1, min(month + 6, 18))]
        candidates, cold = predict(old, validation)
        for model, p in candidates.items():
            e = np.abs(p / validation.price - 1)
            records.append(dict(cutoff=month, model=model, cold_rows=int(cold.sum()),
                                mape=e.mean(), cold_mape=e[cold].mean()))
    out = pd.DataFrame(records)
    out.to_csv(HERE / "rent_listing_history_cv.csv", index=False)
    print(out.pivot_table(index="model", columns="cutoff", values="cold_mape").round(5).to_string())

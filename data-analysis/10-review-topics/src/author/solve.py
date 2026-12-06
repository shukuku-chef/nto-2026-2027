"""Train and validate the Datanto reference solutions on the official CSVs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)
SEED = 31415


def inputs(task):
    path = ROOT / "data" / f"task{task}"
    return [pd.read_csv(path / f"{name}.csv") for name in ("train", "test", "sample_submission")]


def save(task, version, sample, test, values):
    col = sample.columns[1]
    if not test.id.is_unique or set(test.id) != set(sample.id) or not sample.id.is_unique:
        raise ValueError("Invalid test IDs")
    pred = sample.copy()
    pred[col] = pred.id.map(pd.Series(values, index=test.id))
    path = OUT / f"task{task}_{version}.csv"
    pred.to_csv(path, index=False)
    checked = pd.read_csv(path)
    assert checked.columns.equals(sample.columns) and checked.id.equals(sample.id)
    assert np.isfinite(checked[col]).all()
    if task == 10:
        assert pd.api.types.is_integer_dtype(checked[col]) and checked[col].between(0, 5).all()
    else:
        assert checked[col].between(0, 1).all()


def apples():
    tr, te, sample = inputs(2)
    df = pd.get_dummies(pd.concat([tr.drop(columns="spoiled"), te], ignore_index=True)
                        .drop(columns="id"), dtype=float)
    y = tr.spoiled.to_numpy()
    cold = tr.temperature.to_numpy() <= 6
    rows = []
    predictions = {}
    for kind in ("linear", "conditional", "density", "gas", "gas_hinge", "spline", "cold"):
        oof = np.zeros(len(tr))
        tests = []
        for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(tr, y):
            if kind == "cold":
                a = a[cold[a]]
            # Estimate the sensor's temperature response conditional on the other measurements.
            x = df.copy()
            raw_gas = x.ethylene.copy()
            x["log_gas"] = np.log(x.pop("ethylene"))
            x["log_spots"] = np.log1p(x.spots)
            z = x.drop(columns="log_gas")
            slope = Ridge(alpha=1).fit(z.iloc[a], x.log_gas.iloc[a]).coef_[z.columns.get_loc("temperature")]
            x["log_gas"] -= slope * (x.temperature - 4)
            if kind in ("gas", "gas_hinge"):
                raw_slope = Ridge(alpha=1).fit(z.iloc[a], raw_gas.iloc[a]).coef_[z.columns.get_loc("temperature")]
                x["gas_adjusted"] = raw_gas - raw_slope * (x.temperature - 4)
                if kind == "gas_hinge":
                    for col in ("firmness", "spots", "gas_adjusted"):
                        x[col + "_excess"] = (x[col] - x[col].iloc[a].quantile(.75)).clip(lower=0)
            if kind == "density":
                # Mass per unit volume can separate fruit of similar diameter.
                x["density"] = x.mass_g / (x.diameter_mm / 10) ** 3
            if kind in ("conditional", "spline", "density", "gas", "gas_hinge"):
                x["warm"] = (x.temperature - 5).clip(lower=0)
            x = x.drop(columns="temperature")
            xt = x.copy()
            if "warm" in xt:
                xt["warm"] = 0.0
            steps = [StandardScaler(), LogisticRegression(C=1, max_iter=1000)]
            if kind == "spline":
                steps = [SplineTransformer(n_knots=4, knots="uniform")] + steps
            model = make_pipeline(*steps).fit(x.iloc[a], y[a])
            oof[b] = model.predict_proba(xt.iloc[b])[:, 1]
            tests.append(model.predict_proba(xt.iloc[len(tr):])[:, 1])
        groups = pd.cut(tr.temperature, [-np.inf, 6, 9, 12, 15, 18, np.inf])
        grouped = [roc_auc_score(y[idx], oof[idx]) for idx in tr.groupby(groups, observed=True).indices.values()]
        rows.append(dict(model=kind, cold_auc=roc_auc_score(y[cold], oof[cold]),
                         bin_auc=grouped, overall_auc=roc_auc_score(y, oof)))
        predictions[kind] = np.mean(tests, axis=0)
        if kind == "linear":
            save(2, "baseline", sample, te, predictions[kind])
    chosen = max(rows, key=lambda r: r["cold_auc"])["model"]
    save(2, "final", sample, te, predictions[chosen])
    return {"selected": chosen, "experiments": rows}


def reviews():
    tr, te, sample = inputs(10)
    y = tr.topic.to_numpy()
    results = []
    test_scores = {}
    oof = {v: np.zeros((len(y), 6)) for v in ("word", "mixed", "balanced")}
    test_text = te.text.fillna("")
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(tr, y):
        train_parts, eval_parts, test_parts = [], [], []
        for analyzer, span in [("word", (1, 2)), ("char_wb", (3, 5))]:
            vec = TfidfVectorizer(analyzer=analyzer, ngram_range=span, sublinear_tf=True,
                                  min_df=2, dtype=np.float32)
            train_parts.append(vec.fit_transform(tr.text.iloc[a]))
            eval_parts.append(vec.transform(tr.text.iloc[b]))
            test_parts.append(vec.transform(test_text))
        for name in oof:
            n = 1 if name == "word" else 2
            weights = None
            if name == "balanced":
                weights = np.sqrt(compute_sample_weight("balanced", y[a]))
            m = LinearSVC(C=1, random_state=SEED).fit(hstack(train_parts[:n]), y[a], sample_weight=weights)
            oof[name][b] = m.decision_function(hstack(eval_parts[:n]))
            test_scores.setdefault(name, []).append(m.decision_function(hstack(test_parts[:n])))
    for name, scores in oof.items():
        results.append(dict(model=name, accuracy=accuracy_score(y, scores.argmax(axis=1))))
    chosen = max(results, key=lambda r: r["accuracy"])["model"]
    for version, model in [("baseline", "word"), ("final", chosen)]:
        save(10, version, sample, te, np.mean(test_scores[model], axis=0).argmax(axis=1))
    return {"selected": chosen, "experiments": results}


if __name__ == "__main__":
    for task, run in [(2, apples), (10, reviews)]:
        result = run()
        (OUT / f"task{task}_cv.json").write_text(json.dumps(result, indent=2))
        print(task, result, flush=True)

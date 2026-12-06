"""Use shared shell spacing to regularize boundary estimates in task 3."""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import softmax
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import RepeatedStratifiedKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "work/A/3"))
from solve import estimate, train, test

XYZ = ["x", "y", "z"]


def shells(x, y, extra, v, method):
    observed = np.eye(3)[y]
    classes = np.arange(3)

    def residual(parameters, points):
        radius = np.linalg.norm(points - parameters[:3], axis=1)
        fitted_shells = parameters[3] + parameters[4] * classes
        return radius[:, None] - fitted_shells

    initial = np.r_[x.mean(0), 14., 5.]
    params = least_squares(lambda p: residual(p, x)[np.arange(len(x)), y], initial).x
    scale = np.sqrt(np.mean(residual(params, x)[np.arange(len(x)), y]**2))
    for _ in range(10 if "mixture" in method else 0):
        posterior = softmax(-.5 * (residual(params, extra) / scale)**2, axis=1)
        combined = np.vstack([x, extra])
        weights = np.vstack([observed, .24 * posterior])
        sqrt = np.sqrt(weights)
        params = least_squares(lambda p: (sqrt * residual(p, combined)).ravel(), params).x
        scale = np.sqrt(np.sum(weights * residual(params, combined)**2) / weights.sum())
    return softmax(-.5 * (residual(params, v) / scale)**2, axis=1)


def compare(a, b):
    state = {}
    estimate(a, b, "Радиальное расстояние", state)
    va = b[XYZ].to_numpy()
    rad = np.linalg.norm(va - state["center"], axis=1)[:, None]
    baseline = state["classifier"].predict_proba(rad)
    methods = {"A_3_v1": baseline}
    for name in ("equal", "equal_mixture"):
        p = shells(a[XYZ].to_numpy(), a.charge.to_numpy(), test[XYZ].to_numpy(), va, name)
        methods[name] = p
        methods["part_" + name] = (p + baseline) / 2
    return methods


def evaluate():
    scores = []
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=1439)
    for fold, (a, b) in enumerate(cv.split(train, train.charge)):
        y = train.charge.to_numpy()[b]
        for variant, p in compare(train.iloc[a], train.iloc[b]).items():
            scores.append(dict(fold=fold, model=variant, accuracy=accuracy_score(y, p.argmax(axis=1)),
                               loss=log_loss(y, p)))
    scores = pd.DataFrame(scores)
    scores.to_csv(HERE / "shells_cv.csv", index=False)
    print(scores.groupby("model")[["accuracy", "loss"]].mean().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--submission", action="store_true")
    if parser.parse_args().submission:
        p = compare(train, test)["equal_mixture"]
        sample = pd.read_csv(ROOT / "data/3/sample_submission.csv")
        np.testing.assert_array_equal(sample.id, test.id)
        sample.assign(charge=p.argmax(axis=1)).to_csv(HERE / "task_03_equal_shells.csv", index=False)
    else:
        evaluate()

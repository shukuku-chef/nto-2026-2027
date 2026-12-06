"""Compare semisupervised refinement with the earlier crossed-profiles model."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from fake_semisupervised import HERE, ROOT, estimate

sys.path.insert(0, str(ROOT / "work/B/second/5"))
from increment import combined


def forecasts(a, b, test):
    p = combined(a, b)
    semisupervised = dict(estimate(a, b, test))
    residual = semisupervised["unlabelled_1.0"] - semisupervised["mixture"]
    result = {"C_5_v2": p["C_5_v2"], "crossed": p["new_views"],
              "unlabelled": semisupervised["unlabelled_1.0"]}
    result.update({f"crossed_mix_{strength}": p["new_views"] + strength * residual
                   for strength in (.25, .6)})
    return result


def run():
    train = pd.read_csv(ROOT / "data/5/train.csv")
    test = pd.read_csv(ROOT / "data/5/test.csv")
    scores = []
    for seed in (17, 55109, 19067):
        cv = StratifiedKFold(4, shuffle=True, random_state=seed)
        for i, (a, b) in enumerate(cv.split(train, train.annotator_id + train.fake.astype(str))):
            heldout = train.iloc[b]
            use = ~heldout.annotator_id.isin(["A03", "A07"])
            flipped = heldout.annotator_id.eq("A03")
            for name, p in forecasts(train.iloc[a], heldout, test).items():
                scores.append(dict(seed=seed, fold=i, name=name,
                                   broad=roc_auc_score(heldout.fake[use], p[use]),
                                   inverted=roc_auc_score(1 - heldout.fake[flipped], p[flipped])))
    scores = pd.DataFrame(scores)
    scores.to_csv(HERE / "fake_combined_cv.csv", index=False)
    values = scores.pivot_table(index="name", columns="seed", values=["broad", "inverted"])
    print(values.to_string(), flush=True)
    gains = values - values.loc["crossed"]
    eligible = gains.loc[[k for k in gains.index if k.startswith("crossed_mix")]]
    good = eligible.loc[(eligible["broad"].min(axis=1) >= 0)
                        & (eligible["inverted"].mean(axis=1) >= .00030)]
    if not good.empty:
        chosen = good["inverted"].mean(axis=1).idxmax()
        p = forecasts(train, test, test)[chosen]
        pd.DataFrame({"id": test.id, "fake": expit(p)}).to_csv(HERE / "task_05_semisupervised.csv", index=False)
        print("saved", chosen, flush=True)


if __name__ == "__main__":
    run()

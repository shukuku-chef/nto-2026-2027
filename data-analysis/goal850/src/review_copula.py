"""Check whether residual associations between review signals improve the latent label model."""
import sys

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from fake_combined import HERE, ROOT, forecasts

sys.path.insert(0, str(ROOT / "work/C/5"))
from mixture import features, mixture


PAIRS = {
    "author": ((2, 7), (2, 3), (3, 7)),
    "review": ((1, 6), (0, 8), (4, 5), (4, 3)),
}


def soft_bins(train, frame, columns):
    result = []
    for name in columns:
        value = frame[name].to_numpy()
        levels = np.unique(train[name])
        cuts = np.unique(np.quantile(train[name], np.linspace(.125, .875, 7))) if len(levels) > 10 else levels[1:]
        result.append(np.searchsorted(cuts, value, side="right"))
    return np.column_stack(result)


def corrections(train, test, extra):
    state = mixture(train, test, 2, return_state=True)
    frame = pd.concat([train, extra, test], ignore_index=True)
    x, categories = features(frame, state["categories"])
    x = state["scale"].transform(x)
    n = len(train)
    m = n + len(extra)
    y = train.fake.to_numpy()
    annotator = pd.Categorical(train.annotator_id, categories=state["annotator_names"]).codes
    noisy = np.array(state["annotator_p_positive"])[annotator]
    observed = np.where(y[:, None], noisy, 1 - noisy).repeat(2, axis=1)
    density = np.broadcast_to(np.log(state["priors"]), (len(frame), 4)).copy()
    for k, cov in enumerate(state["covariances"]):
        z = x - state["loc"][k]
        density[:, k] -= .5 * (np.linalg.slogdet(cov)[1]
                                + np.einsum("ni,ij,nj->n", z, np.linalg.inv(cov), z))
        for col, probs in enumerate(state["probabilities"][k]):
            density[:, k] += np.log(probs[categories[:, col]])
    columns = ("text_len", "days_after_purchase", "reviewer_age_days", "reviewer_5star_share",
               "rating", "n_photos", "verified_purchase", "reviewer_reviews", "similar_reviews")
    bins = soft_bins(frame.iloc[:m], frame, columns)
    counts = bins.max(axis=0) + 1
    label_weight = np.zeros_like(density[:m])
    label_weight[:n] = np.log(observed)

    def class_log_ratio(score):
        return logsumexp(score[m:, 2:], axis=1) - logsumexp(score[m:, :2], axis=1)

    previous = class_log_ratio(density)
    for family, pairs in PAIRS.items():
        interaction = np.zeros_like(density)
        for _ in range(5):
            responsibility = softmax(density[:m] + .55 * interaction[:m] + label_weight, axis=1)
            interaction[:] = 0
            for a, b in pairs:
                shape = (counts[a], counts[b])
                cell = np.ravel_multi_index((bins[:, a], bins[:, b]), shape)
                for k, weights in enumerate(responsibility.T):
                    observed = np.bincount(cell[:m], weights=weights, minlength=np.prod(shape)).reshape(shape) + 1.
                    independent = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / observed.sum()
                    ratio = (observed + 2.5 * independent) / (3.5 * independent)
                    interaction[:, k] += np.log(ratio).ravel()[cell]
        yield family, class_log_ratio(density + interaction) - previous


def run():
    train = pd.read_csv(ROOT / "data/5/train.csv")
    unlabeled = pd.read_csv(ROOT / "data/5/test.csv")
    records = []
    for seed in (17, 55109, 19067):
        cv = StratifiedKFold(4, shuffle=True, random_state=seed)
        for fold, (a, b) in enumerate(cv.split(train, train.annotator_id + train.fake.astype(str))):
            fitting, valid = train.iloc[a], train.iloc[b]
            previous = forecasts(fitting, valid, unlabeled)["crossed_mix_0.25"]
            adjustment = dict(corrections(fitting, valid, unlabeled))
            yielders = {"accepted recipe": previous, **{k: previous + v for k, v in adjustment.items()},
                        "both": previous + .5 * sum(adjustment.values())}
            for variant, score in yielders.items():
                typical = ~valid.annotator_id.isin(["A03", "A07"])
                inverted = valid.annotator_id.eq("A03")
                records.append(dict(seed=seed, fold=fold, variant=variant,
                                    broad=roc_auc_score(valid.fake[typical], score[typical]),
                                    inverted=roc_auc_score(1 - valid.fake[inverted], score[inverted])))
        print("finished", seed, flush=True)
    results = pd.DataFrame(records)
    results.to_csv(HERE / "review_copula_cv.csv", index=False)
    print(results.pivot_table(index="variant", columns="seed", values=["broad", "inverted"]).to_string())


if __name__ == "__main__":
    run()

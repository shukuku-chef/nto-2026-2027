"""Correct the mixture's response to discrete, bounded review measurements."""
import sys

import numpy as np
import pandas as pd
from scipy.special import logsumexp, ndtr, softmax
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from fake_combined import HERE, ROOT, forecasts

sys.path.insert(0, str(ROOT / "work/C/5"))
from mixture import features, mixture


def marginal_correction(train, holdout, unlabeled):
    state = mixture(train, holdout, 2, return_state=True)
    frame = pd.concat([train, unlabeled, holdout], ignore_index=True)
    raw, categories = features(frame, state["categories"])
    scaled = state["scale"].transform(raw)
    n = len(train)
    m = n + len(unlabeled)
    labels = train.fake.to_numpy()
    annotator = pd.Categorical(train.annotator_id, categories=state["annotator_names"]).codes
    noisy = np.array(state["annotator_p_positive"])[annotator]
    label_weight = np.zeros((m, 4))
    label_weight[:n] = np.log(np.where(labels[:, None], noisy, 1 - noisy).repeat(2, axis=1))
    prior = np.broadcast_to(np.log(state["priors"]), (len(frame), 4)).copy()
    for k, cov in enumerate(state["covariances"]):
        z = scaled - state["loc"][k]
        prior[:, k] -= .5 * (np.linalg.slogdet(cov)[1] + np.einsum("ni,ij,nj->n", z, np.linalg.inv(cov), z))
        for col, probs in enumerate(state["probabilities"][k]):
            prior[:, k] += np.log(probs[categories[:, col]])

    def class_logit(component_score):
        p = component_score[m:]
        return logsumexp(p[:, 2:], axis=1) - logsumexp(p[:, :2], axis=1)

    previous = class_logit(prior)
    corrections = np.zeros_like(prior)
    # Quantile bins respect observed spikes and are established without heldout data.
    cuts = [np.unique(np.quantile(scaled[:m, col], np.linspace(.075, .925, 13))) for col in range(raw.shape[1])]
    bins = [np.searchsorted(edges, scaled[:, col], side="right") for col, edges in enumerate(cuts)]
    means = np.array(state["loc"])
    deviation = np.sqrt(np.diagonal(np.array(state["covariances"]), axis1=1, axis2=2))
    normal_probabilities = []
    for c, edges in enumerate(cuts):
        cdfs = ndtr((edges[:, None] - means[:, c]) / deviation[:, c])
        normal_probabilities.append(np.diff(np.vstack([np.zeros((1, 4)), cdfs, np.ones((1, 4))]), axis=0))
    for _ in range(12):
        responsibilities = softmax(prior[:m] + label_weight + .45 * corrections[:m], axis=1)
        corrections[:] = 0
        for positions, expectation in zip(bins, normal_probabilities):
            for k, weights in enumerate(responsibilities.T):
                regularized = np.maximum(1e-8, expectation[:, k])
                actual = np.bincount(positions[:m], weights=weights, minlength=len(expectation))
                empirical = (actual + 480 * regularized) / (weights.sum() + 480)
                relative = np.log(empirical / regularized).clip(-1.75, 1.75)
                corrections[:, k] += relative[positions]
    return class_logit(prior + corrections) - previous


def run():
    train = pd.read_csv(ROOT / "data/5/train.csv")
    unlabeled = pd.read_csv(ROOT / "data/5/test.csv")
    results = []
    for seed in (17, 55109, 19067):
        cv = StratifiedKFold(4, shuffle=True, random_state=seed)
        for fold, (a, b) in enumerate(cv.split(train, train.annotator_id + train.fake.astype(str))):
            fitting, valid = train.iloc[a], train.iloc[b]
            accepted = forecasts(fitting, valid, unlabeled)["crossed_mix_0.25"]
            correction = marginal_correction(fitting, valid, unlabeled)
            broad = ~valid.annotator_id.isin(["A03", "A07"])
            inverted = valid.annotator_id.eq("A03")
            for weight in (0., .20, .45, .70):
                pred = accepted + weight * correction
                results.append(dict(seed=seed, fold=fold, weight=weight,
                                    broad=roc_auc_score(valid.fake[broad], pred[broad]),
                                    inverted=roc_auc_score(1 - valid.fake[inverted], pred[inverted])))
        print("finished", seed, flush=True)
    table = pd.DataFrame(results)
    table.to_csv(HERE / "fake_marginals_cv.csv", index=False)
    print(table.pivot_table(index="weight", columns="seed", values=["broad", "inverted"]).to_string())


if __name__ == "__main__":
    run()

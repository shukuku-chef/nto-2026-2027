"""Check which properties of a basket the multinomial model leaves unexplained."""
from collections import Counter

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from scipy.stats import binom
from sklearn.feature_extraction.text import CountVectorizer

from receipt_balance import HERE, ROOT, conditional_probabilities


def repeated(product_ids):
    return len(product_ids) - len(set(product_ids))


def main():
    source = ROOT / "data/6"
    model = np.load(ROOT / "work/B/6/model.npz", allow_pickle=False)
    theta, prior = model["theta"], model["prior"]
    background = np.exp(theta) @ softmax(prior)
    vocabulary = {item: i for i, item in enumerate(model["vocabulary"].tolist())}
    train, test, labeled = [pd.read_csv(source / f"{name}.csv") for name in ("unlabeled", "test", "labeled")]
    items = pd.concat([train["items"], test["items"], labeled["items"]], ignore_index=True)
    x = CountVectorizer(vocabulary=vocabulary).transform(items)
    base = x @ theta + prior
    baskets = [[vocabulary[t] for t in s.split()] for s in items]
    original_class = base.argmax(axis=1)
    posterior = softmax(base, axis=1)
    n = len(train)
    a = np.random.default_rng(4137).permutation(n)
    heldout, fitting = a[:15000], a[15000:]
    high = posterior.max(axis=1) > .999

    # A product's likelihood relative to the market identifies each type's characteristic items.
    odds = theta - np.log(background[:, None])
    core = odds > np.log(4)
    length = np.array([len(row) for row in baskets])
    repeats = np.array([repeated(row) for row in baskets])
    first = np.stack([sum(core[row[:len(row) // 2]]) for row in baskets])
    total = x @ core.astype(float)
    expected_repeats = np.zeros_like(base)
    probabilities = np.exp(theta)
    for k in np.unique(length):
        expected_repeats[length == k] = k + (np.expm1(k * np.log1p(-probabilities))).sum(axis=0)
    observed_core = total[np.arange(len(items)), original_class]
    expected_core = length * (core * probabilities).sum(axis=0)[original_class]
    for split, indices in (("fit", fitting), ("holdout", heldout)):
        ix = indices[high[indices]]
        k = original_class[ix]
        position_delta = first[ix, k] - observed_core[ix] * (length[ix] // 2) / length[ix]
        print(split, "first half core excess", np.mean(position_delta),
              "repeat count observed", np.mean(repeats[ix]),
              "expected", np.mean(expected_repeats[ix, k]),
              "core-count residual sd", np.std(observed_core[ix] - expected_core[ix]),
              "binomial sd", np.sqrt(np.mean(expected_core[ix] * (1 - expected_core[ix] / length[ix]))))

    boundary = n + len(test)
    lab_truth = np.argsort(model["mapping"])[labeled.customer_type]
    shifts = np.zeros_like(base)
    for k in range(len(prior)):
        membership = fitting[(original_class[fitting] == k) & high[fitting]]
        prob = (core[:, k] * probabilities[:, k]).sum()
        counts = Counter(zip(length[membership], total[membership, k].astype(int)))
        sizes = Counter(length[membership])
        native = binom.pmf(total[:, k], length, prob)
        empiric = np.array([counts[s, int(c)] for s, c in zip(length, total[:, k])])
        exposure = np.array([sizes[s] for s in length])
        corrected = (empiric + 180 * native) / (exposure + 180)
        shifts[:, k] = np.log(np.maximum(corrected, 1e-14) / np.maximum(native, 1e-14))
    results = []
    for power in (0., .3, .7, 1.):
        revised = base + power * shifts
        lab_score = revised[boundary:]
        truth_logprob = lab_score[np.arange(len(labeled)), lab_truth] - logsumexp(lab_score, axis=1)
        p = softmax(revised[n:boundary], axis=1)
        p = p[:, np.argsort(model["mapping"])]
        confident = posterior[n:boundary].max(axis=1) >= .9
        missing = len(test) // 10 - np.bincount(p[confident].argmax(axis=1), minlength=10)
        if missing.min() >= 0:
            p[~confident] = conditional_probabilities(p[~confident], missing)
        test_class = p.argmax(axis=1)
        results.append(test_class)
        # The correction preserves the component likelihood normalization conditional on length.
        print(power, "heldout marginal gain", np.mean(logsumexp(revised[heldout], axis=1)
                                                      - logsumexp(base[heldout], axis=1)),
              "labeled accuracy", np.mean(lab_score.argmax(axis=1) == lab_truth),
              "labeled loss", -truth_logprob.mean(),
              "changed test labels", np.sum(test_class != results[0]))


if __name__ == "__main__":
    main()

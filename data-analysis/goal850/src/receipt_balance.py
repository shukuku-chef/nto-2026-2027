"""Use the observed near-balance of the test set for ambiguous receipts."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from sklearn.feature_extraction.text import CountVectorizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def conditional_probabilities(p, required):
    """Exact marginals for independent classes conditioned on their total counts."""
    shape = tuple(required + 1)
    state = np.moveaxis(np.indices(shape), 0, -1).reshape(-1, p.shape[1])
    transitions = []
    for k in range(p.shape[1]):
        available = np.flatnonzero(state[:, k] < required[k])
        target = state[available].copy()
        target[:, k] += 1
        transitions.append((available, np.ravel_multi_index(target.T, shape)))
    forward = np.zeros((len(p) + 1, len(state)))
    forward[0, 0] = 1.
    backward = np.zeros_like(forward)
    backward[-1, -1] = 1.
    for i, row in enumerate(p):
        for w, (origin, destination) in zip(row, transitions):
            forward[i + 1, destination] += w * forward[i, origin]
    for i in range(len(p) - 1, -1, -1):
        for w, (origin, destination) in zip(p[i], transitions):
            backward[i, origin] += w * backward[i + 1, destination]
    assert forward[-1, -1] > 0
    conditional = np.stack([
        p[:, k] * np.einsum("ni,ni->n", forward[:-1, origin], backward[1:, destination]) / forward[-1, -1]
        for k, (origin, destination) in enumerate(transitions)
    ], axis=1)
    np.testing.assert_allclose(conditional.sum(axis=1), 1., atol=1e-10)
    np.testing.assert_allclose(conditional.sum(axis=0), required, atol=1e-10)
    return conditional


if __name__ == "__main__":
    data = ROOT / "data/6"
    saved = np.load(ROOT / "work/B/6/model.npz", allow_pickle=False)
    frame = pd.read_csv(data / "test.csv")
    vectorizer = CountVectorizer(vocabulary=saved["vocabulary"].tolist())
    counts = vectorizer.transform(frame["items"])
    p = softmax(counts @ saved["theta"] + saved["prior"], axis=1)
    p = p[:, np.argsort(saved["mapping"])]
    uncertain = p.max(axis=1) < .9
    incumbent = p.argmax(axis=1)
    certain = np.bincount(incumbent[~uncertain], minlength=10)
    required = len(frame) // 10 - certain
    assert required.min() >= 0 and required.sum() == uncertain.sum()
    rng = np.random.default_rng(8642)
    fair = rng.multinomial(certain.sum(), np.ones(10) / 10, size=100_000)
    print("certain per class:", certain.tolist())
    print("remaining per class if balanced:", required.tolist())
    print("multinomial samples with at most this range:", int(np.sum(np.ptp(fair, axis=1) <= np.ptp(certain))))
    posterior = conditional_probabilities(p[uncertain], required)
    destinations = np.repeat(np.arange(10), required)
    local, slots = linear_sum_assignment(-posterior[:, destinations])
    balanced = incumbent.copy()
    balanced[np.flatnonzero(uncertain)[local]] = destinations[slots]
    np.testing.assert_array_equal(np.bincount(balanced), np.full(10, len(frame) // 10))
    # Accuracy scores each receipt individually, so each output chooses its marginal mode.
    accuracy = incumbent.copy()
    accuracy[uncertain] = posterior.argmax(axis=1)
    sample = pd.read_csv(data / "sample_submission.csv")
    np.testing.assert_array_equal(sample.receipt_id, frame.receipt_id)
    sample.assign(customer_type=accuracy).to_csv(HERE / "task_06_balanced.csv", index=False)
    print("changed:", int(np.sum(accuracy != incumbent)))
    print("expected correct, ambiguous:", round(posterior[np.arange(len(local)), incumbent[uncertain]].sum(), 4),
          "→", round(posterior.max(axis=1).sum(), 4))
    print("expected correct if output also balanced:", round(posterior[local, destinations[slots]].sum(), 4))

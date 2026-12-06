"""Cross-fit a log-odds correction using disagreement and within-post confidence."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression

root = Path(__file__).resolve().parent
train = pd.read_csv(root / 'data/train.csv')
labels = sorted(train.label.unique())
truth = pd.Categorical(train.label, categories=labels).codes
names = ['compact-run/tta-five-final', 'compact-run/compact-modern-dual',
         'strict-run-2/compact-modern-dual', 'strict-meta/strict-views-2']
def load(name):
    with np.load(root / (name + '-probs.npz')) as data:
        return data['train'].astype(float)
scores = np.stack([load(name) for name in names])
logs = np.log(scores.clip(1e-7))
base = logs[0]
prior = base.argmax(1)
common_error = (scores.argmax(2) != truth).all(axis=0)
features = [np.ones((len(truth), 1))]
for score in scores:
    ordered = np.sort(score, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    peer_mean = pd.Series(margin).groupby(train.text).transform('mean').to_numpy()
    features.extend((score, margin[:, None], peer_mean[:, None]))
features = np.column_stack(features)
folds = StratifiedGroupKFold(5, shuffle=True, random_state=847)
prob = np.empty_like(base)
risk = np.empty(len(truth))
for fit, held in folds.split(train, truth, train.text):
    detector = LogisticRegression(C=.2, max_iter=400).fit(features[fit], common_error[fit])
    risk[held] = detector.predict_proba(features[held])[:, 1]
    x = features[fit]
    hot = np.eye(3)[truth[fit]]
    def objective(flat):
        w = flat.reshape(-1, 3)
        logits = base[fit] + x @ w
        loss = (logsumexp(logits, axis=1) - (hot * logits).sum(1)).sum()
        gradient = x.T @ (softmax(logits, axis=1) - hot)
        return loss + 5 * (w*w).sum(), (gradient + 10*w).ravel()
    result = minimize(objective, np.zeros(x.shape[1]*3), method='L-BFGS-B', jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    prob[held] = softmax(base[held] + features[held] @ result.x.reshape(-1, 3), axis=1)
pred = prob.argmax(1)
print('common-error prevalence and average precision', common_error.mean(),
      average_precision_score(common_error, risk))
print('macro F1 original/corrected', *(100*f1_score(truth, p, average='macro') for p in (prior, pred)))
print('common errors recovered', sum(common_error & (pred == truth)), 'correct answers lost',
      sum((prior == truth) & (pred != truth)), 'errors fixed', sum((prior != truth) & (pred == truth)))
group, unique = pd.factorize(train.text)
def grouped_matrices(predictions):
    key = 9 * group + 3 * truth + predictions
    return np.bincount(key, minlength=9*len(unique)).reshape(-1, 3, 3)
def macro(matrix):
    return np.mean(200 * matrix.diagonal() / (matrix.sum(0) + matrix.sum(1)))
old, new = map(grouped_matrices, (prior, pred))
rng = np.random.default_rng(42)
deltas = []
for _ in range(2000):
    ix = rng.integers(len(unique), size=len(unique))
    deltas.append(macro(new[ix].sum(0)) - macro(old[ix].sum(0)))
print('paired group bootstrap interval', np.percentile(deltas, [2.5, 97.5]))

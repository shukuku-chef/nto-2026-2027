"""Use official unlabelled review rows to estimate class-dependent feature distributions."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "work/C/5"))
from mixture import features, mixture


def estimate(a, b, extra):
    state = mixture(a, b, 2, return_state=True)
    parties = pd.concat([a, extra, b], ignore_index=True)
    raw, c = features(parties, state["categories"])
    x = state["scale"].transform(raw)
    n, m = len(a), len(a) + len(extra)
    codes = pd.Categorical(a.annotator_id, categories=state["annotator_names"]).codes
    labels = a.fake.to_numpy()
    sizes = [len(v) for v in state["probabilities"][0]]

    def density(prior, modes, covariances, categorical):
        joint = []
        for k, cov in enumerate(covariances):
            delta = x - modes[k]
            ll = (-.5 * (np.linalg.slogdet(cov)[1] + np.einsum("ni,ij,nj->n", delta, np.linalg.inv(cov), delta))
                  + np.log(prior[k]))
            for col, probs in enumerate(categorical[k]):
                ll += np.log(probs[c[:, col]])
            joint.append(ll)
        return np.stack(joint, axis=1)

    def class_score(d):
        return logsumexp(d[m:, 2:], axis=1) - logsumexp(d[m:, :2], axis=1)

    original = density(state["priors"], state["loc"], state["covariances"], state["probabilities"])
    baseline = class_score(original)
    yield "mixture", baseline
    for weight in (.35, .75, 1.):
        probs = np.asarray(state["annotator_p_positive"])
        joint = original.copy()
        for _ in range(18):
            score = joint[:m].copy()
            label_noise = np.where(labels[:, None], probs[codes], 1 - probs[codes])
            score[:n] += np.log(label_noise.repeat(2, axis=1))
            r = softmax(score, axis=1)
            p = r[:n, 2:].sum(axis=1)
            for i, member in enumerate((1 - p, p)):
                probs[:, i] = (1 + np.bincount(codes, weights=member * labels)) / (2 + np.bincount(codes, weights=member))
            r[n:] *= weight
            mass = r.sum(axis=0)
            centers = r.T @ x[:m] / mass[:, None]
            covariances = []
            distributions = []
            for k, center in enumerate(centers):
                delta = x[:m] - center
                covariances.append((delta.T * r[:, k]) @ delta / mass[k] + np.eye(x.shape[1]) * .025)
                freq = [np.bincount(c[:m, j], minlength=sizes[j], weights=r[:, k]) + 1.5 for j in range(len(sizes))]
                distributions.append([v / v.sum() for v in freq])
            joint = density(mass / mass.sum(), centers, covariances, distributions)
        p = class_score(joint)
        yield f"unlabelled_{weight}", p
        yield f"mixed_{weight}", .5 * (p + baseline)


if __name__ == "__main__":
    train = pd.read_csv(ROOT / "data/5/train.csv")
    test = pd.read_csv(ROOT / "data/5/test.csv")
    results = []
    for seed in (17, 55109, 19067):
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        for f, (a, b) in enumerate(cv.split(train, train.annotator_id + train.fake.astype(str))):
            q = train.iloc[b]
            good = ~q.annotator_id.isin(["A03", "A07"])
            inverted = q.annotator_id.eq("A03")
            for name, p in estimate(train.iloc[a], q, test):
                results.append(dict(seed=seed, fold=f, model=name,
                                    broad=roc_auc_score(q.fake[good], p[good]),
                                    inverted=roc_auc_score(1 - q.fake[inverted], p[inverted])))
    scores = pd.DataFrame(results)
    scores.to_csv(HERE / "fake_semisupervised_cv.csv", index=False)
    print(scores.pivot_table(index="model", columns="seed", values=["broad", "inverted"]).to_string())

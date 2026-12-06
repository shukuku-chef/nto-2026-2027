"""Nested model selection for nonlinear multiclass decision boundaries."""
import json
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from reviews_stack import features, model, inputs, save, OUT


def predict(x, y, a, b):
    base = model(.003).fit(x[a], y[a]).predict_proba(x[b])
    z = StandardScaler().fit(x[a]).transform(x)
    scores = {"baseline": base}
    for degree, c in [(1, .1), (2, .3), (3, .5)]:
        clf = SVC(kernel="poly", degree=degree, coef0=1, gamma="scale", C=c,
                  probability=True, random_state=145)
        pred = clf.fit(z[a], y[a]).predict_proba(z[b])
        scores[f"degree{degree}"] = .5 * (pred + base)
    return scores


if __name__ == "__main__":
    tr, te, sample = inputs(10)
    x, _ = features(pd.concat([tr, te]))
    y = tr.topic.to_numpy()
    results = {}
    for seed in (0, 8191, 7879, 6011):
        counts = {}
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, y):
            for name, probs in predict(x, y, a, b).items():
                counts[name] = counts.get(name, 0) + int((probs.argmax(1) == y[b]).sum())
        results[seed] = {k: v/len(tr) for k,v in counts.items()}
        print(seed, results[seed], flush=True)
    best = max(results[0], key=results[0].get)
    accepted = best != "baseline" and all(r[best] >= r["baseline"] for r in results.values()) and sum(r[best]-r["baseline"] for r in results.values()) > .002
    if accepted:
        probs = predict(x, y, np.arange(len(tr)), np.arange(len(tr), len(x)))[best]
        save(10, "margins", sample, te, probs.argmax(1))
    (OUT/"margin_cv.json").write_text(json.dumps(dict(results=results, selected=best, accepted=accepted), indent=2))

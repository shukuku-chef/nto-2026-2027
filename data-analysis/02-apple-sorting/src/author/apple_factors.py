"""Compare smooth maturity and defect factors with the conditional linear model."""
import json
import numpy as np
import pandas as pd
from sklearn.decomposition import FactorAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from solve import inputs, save, OUT


def matrices(frame, a):
    x = pd.get_dummies(frame.drop(columns=["id"]), dtype=float)
    lg = np.log(x.pop("ethylene"))
    x["log_spots"] = np.log1p(x.spots)
    slope = Ridge(alpha=1).fit(x.iloc[a], lg.iloc[a]).coef_[x.columns.get_loc("temperature")]
    x["log_gas"] = lg - slope * (x.temperature - 4)
    nuisance = np.maximum(0, x.pop("temperature").to_numpy() - 5)
    x["warm"] = nuisance
    scale = StandardScaler().fit(x.iloc[a])
    train_design = scale.transform(x)
    x["warm"] = 0
    cold_design = scale.transform(x)
    # Remove size and cultivar differences before inferring maturity.
    covariates = x.filter(regex="^variety_|^storage_days$")
    measures = x[["firmness","brix","red_share","log_spots","log_gas"]]
    residual = measures - Ridge(alpha=1).fit(covariates.iloc[a], measures.iloc[a]).predict(covariates)
    norm = StandardScaler().fit(residual.iloc[a]).transform(residual)
    factors = FactorAnalysis(n_components=2, random_state=41, rotation="varimax").fit(norm[a]).transform(norm)
    f, g = factors.T
    extra = np.column_stack([f*f, g*g, f*g, np.abs(f), np.abs(g)])
    exposure = np.log1p(x.storage_days) - np.log1p(40)
    extra = np.column_stack([extra, f*exposure, g*exposure])
    extra = StandardScaler().fit(extra[a]).transform(extra)
    return train_design, cold_design, extra


if __name__ == "__main__":
    tr, te, sample = inputs(2)
    all_x = pd.concat([tr.drop(columns="spoiled"), te], ignore_index=True)
    y = tr.spoiled.to_numpy()
    cold = tr.temperature.to_numpy() <= 6
    target = cold & (tr.storage_days.to_numpy() >= te.storage_days.min())
    results = {}
    tests = []
    for seed in [31415, 45263, 50341, 0]:
        oof = np.zeros((len(y), 3))
        for a,b in StratifiedKFold(5, shuffle=True, random_state=seed).split(tr,y):
            design, neutral, extra = matrices(all_x, a)
            for i, w in enumerate([0, .03, .15]):
                X = np.column_stack([design, w*extra])
                XT = np.column_stack([neutral, w*extra])
                m = LogisticRegression(C=1, max_iter=1000).fit(X[a], y[a])
                oof[b,i] = m.predict_proba(XT[b])[:,1]
                if seed == 31415:
                    tests.append((i, m.predict_proba(XT[len(tr):])[:,1]))
        results[seed] = [[roc_auc_score(y[g], p[g]) for g in (cold,target)] for p in oof.T]
        print(seed, results[seed], flush=True)
    best = max(range(3), key=lambda i:results[31415][i][1])
    accept = best > 0 and all(r[best][1] > r[0][1] and r[best][0] >= r[0][0] for r in results.values())
    if accept:
        save(2, "factors", sample, te, np.mean([p for i,p in tests if i==best], axis=0))
    (OUT/"factor_cv.json").write_text(json.dumps(dict(results=results, selected=best, accepted=accept),indent=2))

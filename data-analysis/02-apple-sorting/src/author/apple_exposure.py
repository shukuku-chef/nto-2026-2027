"""Estimate storage-induced spoilage with a temperature-duration interaction."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from apple_factors import matrices
from solve import inputs, save, OUT

if __name__ == "__main__":
    tr, te, sample = inputs(2)
    df = pd.concat([tr.drop(columns="spoiled"), te], ignore_index=True)
    y = tr.spoiled.to_numpy()
    groups = [tr.temperature <= 6, (tr.temperature <= 6) & (tr.storage_days >= te.storage_days.min())]
    warm = np.maximum(df.temperature.to_numpy()-5, 0)
    days = df.storage_days.to_numpy()
    scores, tests = {}, {}
    for seed in (31415,45263,50341,0):
        oof = np.zeros((len(y),3))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y):
            x, neutral, _ = matrices(df,a)
            for idx in range(3):
                extra = [warm*days]
                if idx == 2:
                    extra.extend([warm**2, warm*np.log(df.ethylene), warm*df.firmness])
                z = np.column_stack(extra) if idx else np.zeros((len(df),1))
                sc = StandardScaler().fit(z[a])
                train = np.column_stack([x,sc.transform(z)])
                test = np.column_stack([neutral,sc.transform(np.zeros_like(z))])
                m = LogisticRegression(C=.5,max_iter=1000).fit(train[a],y[a])
                oof[b,idx] = m.predict_proba(test[b])[:,1]
                tests.setdefault(idx,[]).append(m.predict_proba(test[len(y):])[:,1])
        scores[seed] = [[roc_auc_score(y[g],p[g]) for g in groups] for p in oof.T]
    winner = max(range(3),key=lambda i:scores[31415][i][1])
    accepted = winner>0 and all(r[winner][1]>r[0][1] for r in scores.values())
    if accepted:
        save(2,"exposure",sample,te,np.mean(tests[winner],axis=0))
    result = dict(scores=scores, winner=winner, accepted=accepted)
    (OUT/"exposure_cv.json").write_text(json.dumps(result,indent=2))
    print(result)

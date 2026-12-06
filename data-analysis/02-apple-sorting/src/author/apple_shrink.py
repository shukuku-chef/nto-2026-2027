"""Shrink weak coefficients using the observed-information matrix inside each fold."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from apple_factors import matrices
from solve import inputs, save, OUT

if __name__ == "__main__":
    tr,te,sample=inputs(2)
    df=pd.concat([tr.drop(columns="spoiled"),te],ignore_index=True)
    y=tr.spoiled.to_numpy()
    cold=tr.temperature.to_numpy()<=6
    subset=cold&(tr.storage_days.to_numpy()>=te.storage_days.min())
    rows,tests={},{}
    for seed in (31415,45263,50341,0):
        oof=np.zeros((len(y),3))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y):
            x,z,_=matrices(df,a)
            # Drop one dummy to make the variance of the other contrasts identifiable.
            x=np.delete(x,-4,axis=1);z=np.delete(z,-4,axis=1)
            x=np.column_stack([np.ones(len(x)),x]);z=np.column_stack([np.ones(len(z)),z])
            est=LogisticRegression(C=1,max_iter=2000,fit_intercept=False).fit(x[a],y[a])
            coef=est.coef_[0]
            p=expit(x[a]@coef)
            hessian=x[a].T@((p*(1-p))[:,None]*x[a])+np.eye(len(coef))
            var=np.diag(np.linalg.inv(hessian))
            for i, prior in enumerate((0,1,4)):
                keep=coef**2/(coef**2+prior*var+1e-12)
                keep[0]=1
                pred=expit(z@(coef*keep))
                oof[b,i]=pred[b]
                tests.setdefault(i,[]).append(pred[len(y):])
        rows[seed]=[[roc_auc_score(y[g],p[g]) for g in (cold,subset)] for p in oof.T]
    win=max(range(3),key=lambda i:rows[31415][i][1])
    accept=win>0 and all(r[win][1]>r[0][1] and r[win][0]>r[0][0] for r in rows.values())
    if accept:save(2,"shrink",sample,te,np.mean(tests[win],axis=0))
    result=dict(cv=rows,winner=win,accepted=accept)
    (OUT/"shrink_cv.json").write_text(json.dumps(result,indent=2))
    print(result)

"""Fit Gaussian-threshold and label-noise links under the same temperature intervention."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit, ndtr
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from apple_factors import matrices
from solve import inputs, OUT, save


def fit(x,y,kind):
    def objective(beta):
        z=x@beta
        if kind=="probit":
            p=ndtr(z)
            dp=np.exp(-z*z/2)/np.sqrt(2*np.pi)
        else:
            p=expit(z)
            dp=p*(1-p)
            if kind=="noise":
                dp=.96*dp
                p=.02+.96*p
        p=np.clip(p,1e-12,1-1e-12)
        penalty=beta.copy()
        penalty[0]=0
        loss=-np.sum(y*np.log(p)+(1-y)*np.log1p(-p))+.5*penalty@penalty
        grad=x.T@((p-y)*dp/(p*(1-p)))+penalty
        return loss,grad
    result=minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":400,"ftol":1e-12})
    assert result.success
    return result.x


if __name__=="__main__":
    tr,te,sample=inputs(2)
    frame=pd.concat([tr.drop(columns="spoiled"),te],ignore_index=True)
    y=tr.spoiled.to_numpy()
    cold=(tr.temperature<=6).to_numpy()
    common=cold&(tr.storage_days>=te.storage_days.min()).to_numpy()
    names=["logit","probit","noise"]
    rows,tests={}, {k:[] for k in names}
    for seed in [31415,45263,50341,0]:
        oof={k:np.zeros(len(tr)) for k in names}
        for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y):
            x,z,_=matrices(frame,a)
            x=np.column_stack([np.ones(len(x)),x]);z=np.column_stack([np.ones(len(z)),z])
            for k in names:
                beta=fit(x[a],y[a],k)
                probs=ndtr(z@beta) if k=="probit" else expit(z@beta)
                if k=="noise":probs=.02+.96*probs
                oof[k][b]=probs[b]
                tests[k].append(probs[len(y):])
        rows[seed]={k:[roc_auc_score(y[g],v[g]) for g in (cold,common)] for k,v in oof.items()}
    best=max(names,key=lambda k:rows[31415][k][1])
    accepted=best!="logit" and all(r[best][1]>r["logit"][1] for r in rows.values())
    if accepted:save(2,"link",sample,te,np.mean(tests[best],axis=0))
    result=dict(cv=rows,best=best,accepted=accepted)
    (OUT/"link_cv.json").write_text(json.dumps(result,indent=2))
    print(result)

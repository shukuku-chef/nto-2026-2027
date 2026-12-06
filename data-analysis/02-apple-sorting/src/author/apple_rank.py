"""Fit a ranking loss on pairs of apples scanned at similar temperatures."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from apple_factors import matrices
from solve import inputs, OUT, save


def ranker(x,y,t,seed):
    rng=np.random.default_rng(seed)
    groups=np.digitize(t,[6,8,10,12,14,16,18])
    differences=[]
    for group in np.unique(groups):
        a=np.flatnonzero((groups==group)&(y==1))
        b=np.flatnonzero((groups==group)&(y==0))
        if len(a) and len(b):
            n=40*(len(a)+len(b))
            differences.append(x[rng.choice(a,n)]-x[rng.choice(b,n)])
    d=np.vstack(differences)
    def fun(w):
        scores=d@w
        value=np.logaddexp(0,-scores).mean()+.00025*(w@w)
        grad=-(expit(-scores)@d)/len(d)+.0005*w
        return value,grad
    r=minimize(fun,np.zeros(d.shape[1]),jac=True,method="L-BFGS-B")
    assert r.success
    return r.x


if __name__=="__main__":
    tr,te,sample=inputs(2); y=tr.spoiled.to_numpy()
    df=pd.concat([tr.drop(columns="spoiled"),te],ignore_index=True)
    t=tr.temperature.to_numpy();days=tr.storage_days.to_numpy()
    cold=(t<=6)&(days>=10)
    masks=[cold,cold&(days<=40),cold&(days>40)]
    results={};tests=[]
    for seed in [31415,45263,50341,0]:
        scores=np.zeros((len(tr),2))
        for k,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y)):
            x,z,_=matrices(df,a)
            base=LogisticRegression(C=1,max_iter=1000).fit(x[a],y[a])
            base_score=base.decision_function(z)
            w=ranker(z[a,:-1],y[a],t[a],k+seed)
            ranked=z[:,:-1]@w
            ranked=(ranked-ranked[a].mean())*(base_score[a].std()/ranked[a].std())+base_score[a].mean()
            pred=np.column_stack([base_score,(ranked+base_score)/2])
            scores[b]=pred[b];tests.append(expit(pred[len(y):,1]))
        results[seed]=[[roc_auc_score(y[g],p[g]) for g in masks] for p in scores.T]
    delta=np.diff(np.array(list(results.values())),axis=1)[:,0,:]
    accepted=bool(np.all(delta[:,0]>0) and np.all(delta.mean(0)>0))
    if accepted:save(2,"rank",sample,te,np.mean(tests,axis=0))
    result=dict(cv=results,accepted=accepted)
    (OUT/"rank_cv.json").write_text(json.dumps(result,indent=2))
    print(result)

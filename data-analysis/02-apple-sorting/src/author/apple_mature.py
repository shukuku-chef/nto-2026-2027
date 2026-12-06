"""Test the mature-fruit correction selected in the first forest experiment."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from apple_factors import matrices
from solve import inputs, OUT, save

if __name__=="__main__":
    tr,te,sample=inputs(2);y=tr.spoiled.to_numpy()
    df=pd.concat([tr.drop(columns='spoiled'),te],ignore_index=True)
    t=tr.temperature.to_numpy();days=tr.storage_days.to_numpy()
    cold=(t<=6)&(days>=10);masks=[cold,cold&(days<=40),cold&(days>40)]
    rows={};tests=[]
    for seed in [821,3557,4999,6791]:
        oof=np.zeros((len(y),3))
        for fold,(a,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y)):
            x,z,_=matrices(df,a)
            base=LogisticRegression(C=1,max_iter=1000).fit(x[a],y[a]);p=base.predict_proba(x[a])[:,1]
            h=np.maximum(.02,p*(1-p))
            neutral=base.decision_function(z)
            out=[neutral]
            for leaf in [40,150]:
                tree=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=leaf,max_features=.8,
                    max_depth=8,bootstrap=True,random_state=seed+fold,n_jobs=2)
                tree.fit(x[a],(y[a]-p)/h,sample_weight=h)
                gate=np.clip((df.storage_days.to_numpy()-40)/10,0,1)
                out.append(neutral+.6*gate*tree.predict(z))
            scores=np.column_stack(out);oof[b]=scores[b];tests.append(expit(scores[len(y):]))
        rows[seed]=[[roc_auc_score(y[g],p[g]) for g in masks] for p in oof.T]
        print(seed,rows[seed],flush=True)
    arr=np.array(list(rows.values()))
    winner=1  # Fixed from the mature-age subgroup of the exploratory run.
    d=arr[1:,winner,:]-arr[1:,0,:]
    accept=bool(winner and np.all(d[:,0]>0) and np.all(d[:,2]>0))
    if accept:save(2,'mature',sample,te,np.mean(tests,axis=0)[:,winner])
    (OUT/'mature_cv.json').write_text(json.dumps(dict(cv=rows,winner=winner,accepted=accept),indent=2))

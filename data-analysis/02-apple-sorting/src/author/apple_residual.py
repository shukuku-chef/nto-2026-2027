"""Learn small deviations from the conditional risk model on the log-odds scale."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from apple_factors import matrices
from solve import inputs, OUT, save


def predict(x, z, a, y):
    model=LogisticRegression(C=1,max_iter=1000).fit(x[a],y[a])
    train=model.decision_function(x[a])
    pred=model.decision_function(z)
    out=[pred.copy()]
    for i in range(60):
        p=expit(train); h=np.maximum(.02,p*(1-p))
        tree=DecisionTreeRegressor(max_depth=2,min_samples_leaf=100,random_state=i)
        tree.fit(x[a],(y[a]-p)/h,sample_weight=h)
        train+=.04*tree.predict(x[a]); pred+=.04*tree.predict(z)
        if i in (9,29,59):out.append(pred.copy())
    return out


if __name__=="__main__":
    tr,te,s=inputs(2);y=tr.spoiled.to_numpy()
    df=pd.concat([tr.drop(columns="spoiled"),te],ignore_index=True)
    t=tr.temperature.to_numpy();days=tr.storage_days.to_numpy()
    cold=(t<=6)&(days>=10)
    masks=[cold,cold&(days<=40),cold&(days>40)]
    rows={};tests=[]
    for seed in (31415,45263,50341,0):
        oof=np.zeros((len(y),4))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y):
            x,z,_=matrices(df,a)
            p=np.stack(predict(x,z,a,y),axis=1)
            oof[b]=p[b]; tests.append(expit(p[len(y):]))
        rows[seed]=[[roc_auc_score(y[g],p[g]) for g in masks] for p in oof.T]
    win=int(np.argmax(np.array(rows[31415])[:,0]))
    deltas=np.array(list(rows.values()))[:,win,:]-np.array(list(rows.values()))[:,0,:]
    take=bool(win and np.all(deltas[:,0]>0) and np.all(deltas.mean(0)>0))
    if take:save(2,"residual",s,te,np.mean(tests,axis=0)[:,win])
    result=dict(cv=rows,winner=win,accepted=take)
    (OUT/"tree_residual_cv.json").write_text(json.dumps(result,indent=2));print(result)

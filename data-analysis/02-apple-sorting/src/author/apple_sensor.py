"""Estimate the ethylene sensor response separately on the laboratory and line."""
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import StratifiedKFold, KFold, GroupKFold
from sklearn.metrics import roc_auc_score
from solve import inputs, OUT, save


def basis(temp,knots):
    return np.column_stack([temp-4]+[np.maximum(temp-k,0)-max(4-k,0) for k in knots])


def calibrate(data,idx,knots):
    # Use stable fruit measurements to avoid attributing ripeness to scanning temperature.
    z=data.drop(columns=['temperature','log_gas'])
    t=basis(data.temperature.to_numpy(),knots)
    zscale=StandardScaler().fit(z.iloc[idx])
    design=np.column_stack([zscale.transform(z),t])
    reg=Ridge(alpha=3).fit(design[idx],data.log_gas.iloc[idx])
    return t@reg.coef_[-t.shape[1]:],reg.predict(design)


def risk(a,x,delta,y):
    warm=np.maximum(0,x.temperature.to_numpy()-5)
    z=x.drop(columns='temperature').copy()
    z['log_gas']-=delta
    z['warm']=warm
    sc=StandardScaler().fit(z.iloc[a]);m=LogisticRegression(C=1,max_iter=1500).fit(sc.transform(z.iloc[a]),y[a])
    z['warm']=0.
    return m.predict_proba(sc.transform(z))[:,1]


if __name__=='__main__':
    tr,te,s=inputs(2);n=len(tr);y=tr.spoiled.to_numpy()
    df=pd.get_dummies(pd.concat([tr.drop(columns='spoiled'),te],ignore_index=True).drop(columns='id'),dtype=float)
    df['log_gas']=np.log(df.pop('ethylene'));df['log_spots']=np.log1p(df.spots)
    cold=(tr.temperature.to_numpy()<=6)&(tr.storage_days.to_numpy()>=10)
    splits={str(k):list(StratifiedKFold(5,shuffle=True,random_state=k).split(tr,y)) for k in (0,1499,7229)}
    splits['by_day']=list(GroupKFold(5).split(tr,y,tr.storage_days))
    configs=[[],[6],[6,12,16]]
    rows={};tests=[]
    for key,folds in splits.items():
        oof=np.zeros((n,3));errors=np.zeros((len(te),3))
        testfolds=KFold(5,shuffle=True,random_state=41).split(te)
        for (a,b),(ta,tb) in zip(folds,testfolds):
            preds=[]
            for j,knots in enumerate(configs):
                lab_delta,lab_pred=calibrate(df,a,knots)
                # Allow a target intercept in the transfer benchmark.
                if j==0:
                    line_delta=lab_delta.copy();line_pred=lab_pred+np.mean(df.log_gas.to_numpy()[n+ta]-lab_pred[n+ta])
                else:
                    line_delta,line_pred=calibrate(df,n+ta,knots)
                errors[tb,j]=line_pred[n+tb]-df.log_gas.to_numpy()[n+tb]
                delta=lab_delta.copy();delta[n:]=line_delta[n:]
                p=risk(a,df,delta,y);oof[b,j]=p[b];preds.append(p[n:])
            tests.append(np.stack(preds,axis=1))
        rows[key]=[[roc_auc_score(y[cold],oof[cold,j]),float(np.sqrt(np.mean(errors[:,j]**2)))] for j in range(3)]
    arr=np.array(list(rows.values()));k=int(np.argmin(arr[0,:,1]))
    take=bool(k and np.all(arr[1:,k,1]<arr[1:,0,1]) and np.mean(arr[1:,k,0]-arr[1:,0,0])>=0)
    if take:save(2,'sensor',s,te,np.mean(tests,axis=0)[:,k])
    result=dict(cv=rows,winner=k,accepted=take)
    (OUT/'sensor_cv.json').write_text(json.dumps(result,indent=2));print(result)

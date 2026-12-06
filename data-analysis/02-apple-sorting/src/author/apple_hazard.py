"""Separate intrinsic spoilage from damage acquired in warm storage."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold,GroupKFold
from sklearn.metrics import roc_auc_score
from apple_factors import matrices
from solve import inputs,OUT,save


def fit(x,heat,y,kind):
    d=x.shape[1]
    def calc(theta):
        b=theta[:d];k,c=theta[d:];intrinsic=expit(x@b)
        if kind=='competing':
            z=k*heat+c
            survival=np.exp(-np.logaddexp(0,z)+np.logaddexp(0,c))
            p=1-(1-intrinsic)*survival
            db=survival*intrinsic*(1-intrinsic)
            dk=(1-p)*expit(z)*heat
            dc=(1-p)*(expit(z)-expit(c))
        else:
            scale=np.exp(c*heat)
            p=expit((x@b)*scale+k*heat)
            db=p*(1-p)*scale
            dk=p*(1-p)*heat
            dc=p*(1-p)*(x@b)*scale*heat
        p=np.clip(p,1e-12,1-1e-12)
        err=(p-y)/(p*(1-p));pen=b.copy();pen[0]=0
        loss=-(y*np.log(p)+(1-y)*np.log1p(-p)).sum()+.5*pen@pen
        return loss,np.r_[x.T@(err*db)+pen,err@dk,err@dc]
    bounds=[(None,None)]*d+[(0,12),(-7,3) if kind=='competing' else ((-.7,.7) if kind=='slope' else (0,0))]
    theta=np.r_[np.zeros(d),2.,-2. if kind=='competing' else 0.]
    res=minimize(calc,theta,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':400,'ftol':1e-11})
    assert res.success,res.message
    return res.x[:d]


if __name__=='__main__':
    tr,te,s=inputs(2);y=tr.spoiled.to_numpy()
    df=pd.concat([tr.drop(columns='spoiled'),te],ignore_index=True)
    heat=np.maximum(0,tr.temperature.to_numpy()-5)/5
    days=tr.storage_days.to_numpy()
    cold=(tr.temperature.to_numpy()<=6)&(days>=10)
    strata=df.variety.astype(str)+'_'+(df.storage_days//10).astype(str)
    ratio=strata.iloc[len(y):].value_counts(normalize=True)/strata.iloc[:len(y)][cold].value_counts(normalize=True)
    weight=strata.iloc[:len(y)].map(ratio).fillna(0).to_numpy()
    folds={str(seed):list(StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y)) for seed in (1723,2011,9871)}
    folds['by_day']=list(GroupKFold(5).split(tr,y,days))
    rows={};tests=[]
    for key,splits in folds.items():
        oof=np.empty((len(y),3))
        for a,b in splits:
            _,z,_=matrices(df,a);x=np.column_stack([np.ones(len(df)),z[:,:-1]])
            pred=np.stack([expit(x@fit(x[a],heat[a],y[a],k)) for k in ['logit','competing','slope']],axis=1)
            oof[b]=pred[b];tests.append(pred[len(y):])
        rows[key]=[[roc_auc_score(y[cold],p[cold]),roc_auc_score(y[cold],p[cold],sample_weight=weight[cold])] for p in oof.T]
    arr=np.array(list(rows.values()));win=int(np.argmax(arr[0,:,1]));d=arr[1:,win,:]-arr[1:,0,:]
    take=bool(win and np.all(d.mean(0)>0) and d[-1,1]>0 and np.median(d[:,1])>0)
    if take:save(2,'hazard',s,te,np.mean(tests,axis=0)[:,win])
    result=dict(cv=rows,winner=win,accepted=take)
    (OUT/'hazard_cv.json').write_text(json.dumps(result,indent=2));print(result)

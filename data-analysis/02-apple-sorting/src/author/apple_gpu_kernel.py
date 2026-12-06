"""Smooth nonlinear responses of sensor measurements around the conditional apple model."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold,GroupKFold
from sklearn.metrics import roc_auc_score
from apple_factors import matrices
from solve import inputs,OUT,save


def kernel(xp,x,ref):
    # Additive smooth corrections, plus a weak interaction term.
    numeric=[0,1,2,3,4,5,6,-3,-2,-1]
    K=xp.zeros((x.shape[0],ref.shape[0]),dtype=xp.float32)
    for j in numeric:
        distance=x[:,j,None]-ref[None,:,j]
        K+=xp.exp(-.5*distance**2)
    K/=len(numeric)
    return .65*K+.35*K**3


if __name__=='__main__':
    import cupy as cp
    print(cp.cuda.runtime.getDeviceProperties(0)['name'],flush=True)
    tr,te,s=inputs(2);y=tr.spoiled.to_numpy()
    df=pd.concat([tr.drop(columns='spoiled'),te],ignore_index=True)
    cold=(tr.temperature.to_numpy()<=6)&(tr.storage_days.to_numpy()>=10)
    strata=df.variety.astype(str)+'_'+(df.storage_days//10).astype(str)
    ratio=strata.iloc[len(y):].value_counts(normalize=True)/strata.iloc[:len(y)][cold].value_counts(normalize=True)
    weight=strata.iloc[:len(y)].map(ratio).fillna(0).to_numpy()
    rows={};tests=[]
    splits={str(seed):list(StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y)) for seed in (1723,2011,9871)}
    splits['by_day']=list(GroupKFold(5).split(tr,y,tr.storage_days))
    for key,folds in splits.items():
        oof=np.empty((len(y),4))
        for a,b in folds:
            x,z,_=matrices(df,a)
            base=LogisticRegression(C=1,max_iter=1000).fit(x[a],y[a])
            p=base.predict_proba(x[a])[:,1]
            h=cp.asarray(np.sqrt(np.maximum(.01,p*(1-p))),dtype=cp.float32)
            ref=cp.asarray(x[a],dtype=cp.float32)
            gram=kernel(cp,ref,ref)*h[:,None]*h[None,:]
            inds=np.r_[b,np.arange(len(y),len(df))]
            kt=kernel(cp,cp.asarray(z[inds],dtype=cp.float32),ref)
            initial=base.decision_function(z[inds]);pred=[initial]
            rhs=cp.asarray(y[a]-p,dtype=cp.float32)/h
            for ridge in [1.,5.,20.]:
                matrix=gram.copy();matrix.flat[::len(a)+1]+=ridge
                beta=cp.linalg.solve(matrix,rhs)
                pred.append(initial+cp.asnumpy(kt@(h*beta)))
            out=np.column_stack(pred);oof[b]=out[:len(b)];tests.append(expit(out[len(b):]))
        rows[key]=[[roc_auc_score(y[cold],p[cold]),roc_auc_score(y[cold],p[cold],sample_weight=weight[cold])] for p in oof.T]
        print(key,rows[key],flush=True)
    arr=np.array(list(rows.values()))
    k=int(np.argmax(arr[0,:,1]));d=arr[1:,k,:]-arr[1:,0,:]
    take=bool(k and np.all(d.mean(0)>0) and d[-1,1]>0 and np.median(d[:,1])>.0001)
    if take:save(2,'smooth',s,te,np.mean(tests,axis=0)[:,k])
    (OUT/'smooth_cv.json').write_text(json.dumps(dict(cv=rows,winner=k,accepted=take),indent=2))

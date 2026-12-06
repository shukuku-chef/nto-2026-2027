"""Allow the risk score's precision to depend on count-like measurements."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold,GroupKFold
from apple_factors import matrices
from solve import inputs,save,OUT

def train(x,noise,warm,y,prior):
    n,d=x.shape
    def objective(theta):
        beta=theta[:d];g=theta[d:-1];heat=theta[-1]
        logscale=noise@g
        scale=np.exp(logscale)
        index=x@beta;score=index*scale+heat*warm
        err=expit(score)-y
        penalty=beta.copy();penalty[0]=0
        loss=np.sum(np.logaddexp(0,score)-y*score)+.5*(penalty@penalty+prior*g@g+heat*heat)
        grad=np.r_[x.T@(err*scale)+penalty,noise.T@(err*index*scale)+prior*g,err@warm+heat]
        return loss,grad
    bounds=[(None,None)]*d+[(-.22,.22)]*noise.shape[1]+[(0,None)]
    opt=minimize(objective,np.zeros(d+noise.shape[1]+1),jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':300,'ftol':1e-10})
    assert opt.success,opt.message
    return opt.x[:d],opt.x[d:-1]

if __name__=='__main__':
    tr,te,s=inputs(2);y=tr.spoiled.to_numpy();df=pd.concat([tr.drop(columns='spoiled'),te],ignore_index=True)
    warm=np.maximum(0,tr.temperature.to_numpy()-5)/5
    days=tr.storage_days.to_numpy();cold=(tr.temperature.to_numpy()<=6)&(days>=10)
    strata=df.variety.astype(str)+'_'+(df.storage_days//10).astype(str)
    ratio=strata.iloc[len(y):].value_counts(normalize=True)/strata.iloc[:len(y)][cold].value_counts(normalize=True)
    wt=strata.iloc[:len(y)].map(ratio).fillna(0).to_numpy()
    folds={str(i):list(StratifiedKFold(5,shuffle=True,random_state=i).split(tr,y)) for i in [1723,2011,9871]}
    folds['by_day']=list(GroupKFold(5).split(tr,y,days));rows={};tests=[]
    for key,splits in folds.items():
        oof=np.zeros((len(y),3))
        for a,b in splits:
            _,z,_=matrices(df,a)
            x=np.column_stack([np.ones(len(df)),z[:,:-1]])
            # Both log-spots and log-gas are measured with signal-dependent precision.
            raw=np.column_stack([z[:,-3],z[:,-2],z[:,3]]).clip(-3,3)
            ps=[]
            for j in [0,1,2]:
                noises=np.zeros((len(z),1)) if j==0 else raw
                beta,g=train(x[a],noises[a],warm[a],y[a],300 if j==1 else 1200)
                ps.append(expit((x@beta)*np.exp(noises@g)))
            p=np.column_stack(ps);oof[b]=p[b];tests.append(p[len(y):])
        rows[key]=[[roc_auc_score(y[cold],p[cold]),roc_auc_score(y[cold],p[cold],sample_weight=wt[cold])] for p in oof.T]
    arr=np.array(list(rows.values()));k=int(np.argmax(arr[0,:,1]));d=arr[1:,k]-arr[1:,0]
    take=bool(k and d[:,1].mean()>.0001 and d[-1,1]>0 and d[:,0].mean()>=0)
    if take:save(2,'precision',s,te,np.mean(tests,axis=0)[:,k])
    result=dict(cv=rows,winner=k,accepted=take)
    (OUT/'precision_cv.json').write_text(json.dumps(result,indent=2));print(result)

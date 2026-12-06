"""Compare likelihood-fitted count noise with the submitted moment-based estimator."""
import json
import numpy as np
import pandas as pd
from scipy.special import digamma,gammaln,logsumexp
from scipy.optimize import minimize
from numpy.polynomial.hermite import hermgauss
from sklearn.linear_model import LogisticRegression,PoissonRegressor
from sklearn.model_selection import StratifiedKFold,GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from apple_counts import posterior
from apple_factors import matrices
from solve import inputs,OUT,save


def fit_measurement(x,count,a,kind):
    X=np.column_stack([np.ones(len(x)),np.delete(x,[6,-3,-1],axis=1)])
    train=X[a];n=count[a]
    nodes,weights=hermgauss(20);nodes=nodes*np.sqrt(2);weights=np.log(weights/np.sqrt(np.pi))
    initial=PoissonRegressor(alpha=.02,max_iter=500).fit(train[:,1:],n)
    w0=np.r_[initial.intercept_,initial.coef_,0.]
    def loss(w):
        beta=w[:-1];eta=train@beta;alpha=np.exp(w[-1])
        if kind=='gamma':
            mu=np.exp(np.clip(eta,-15,12))
            logs=gammaln(n+alpha)-gammaln(alpha)+alpha*np.log(alpha)+n*eta-(n+alpha)*np.log(alpha+mu)
            grad_mu=(n-mu)*alpha/(mu+alpha)
            grad_scale=(digamma(n+alpha)-digamma(alpha)+np.log(alpha)+1-np.log(alpha+mu)-(n+alpha)/(alpha+mu))*alpha
        else:
            value=eta[:,None]+nodes*alpha;mu=np.exp(value.clip(-20,16))
            joint=weights+n[:,None]*value-mu
            logs=logsumexp(joint,axis=1);mass=np.exp(joint-logs[:,None])
            deriv=mass*(n[:,None]-mu)
            grad_mu=deriv.sum(1);grad_scale=(deriv*nodes*alpha).sum(1)
        reg=beta.copy();reg[0]=0
        return -logs.sum()+.5*8*reg@reg,np.r_[-train.T@grad_mu+8*reg,-grad_scale.sum()]
    opt=minimize(loss,w0,jac=True,method='L-BFGS-B',bounds=[(None,None)]*(len(w0)-1)+[(-3,4) if kind=='gamma' else (-3,.8)],options={'maxiter':160,'ftol':1e-9})
    assert opt.success,opt.message
    beta=opt.x[:-1];alpha=np.exp(opt.x[-1]);eta=X@beta
    if kind=='gamma':
        rate=1+alpha/np.exp(eta)
        return np.column_stack([(count+alpha)/rate,digamma(count+alpha)-np.log(rate)])
    value=eta[:,None]+alpha*nodes
    joint=weights+count[:,None]*value-np.exp(value.clip(-20,16))
    mass=np.exp(joint-logsumexp(joint,axis=1,keepdims=True))
    return np.column_stack([(mass*np.exp(value)).sum(1),(mass*value).sum(1)])


if __name__=='__main__':
    tr,te,s=inputs(2);n=len(tr);y=tr.spoiled.to_numpy();df=pd.concat([tr.drop(columns='spoiled'),te],ignore_index=True)
    days=tr.storage_days.to_numpy();cold=(tr.temperature.to_numpy()<=6)&(days>=10)
    cell=df.variety.astype(str)+'_'+(df.storage_days//10).astype(str)
    ratios=cell.iloc[n:].value_counts(normalize=True)/cell.iloc[:n][cold].value_counts(normalize=True)
    wt=cell.iloc[:n].map(ratios).fillna(0).to_numpy();count=df.spots.to_numpy()
    folds={str(i):list(StratifiedKFold(5,shuffle=True,random_state=i).split(tr,y)) for i in [1319,2531,4787]}
    folds['by_day']=list(GroupKFold(5).split(tr,y,days));rows={};tests=[]
    for key,splits in folds.items():
        oof=np.empty((n,3))
        for a,b in splits:
            x,z,_=matrices(df,a);pred=[]
            for kind in ('moments','gamma','lognormal'):
                f=posterior(z,count,a) if kind=='moments' else fit_measurement(z,count,a,kind)
                f=.5*StandardScaler().fit(f[a]).transform(f)
                xx=np.column_stack([x,f]);zz=np.column_stack([z,f])
                m=LogisticRegression(C=1,max_iter=1500).fit(xx[a],y[a])
                pred.append(m.predict_proba(zz)[:,1])
            p=np.column_stack(pred);oof[b]=p[b];tests.append(p[n:])
        rows[key]=[[roc_auc_score(y[cold],p[cold]),roc_auc_score(y[cold],p[cold],sample_weight=wt[cold])] for p in oof.T]
        print(key,rows[key],flush=True)
    arr=np.array(list(rows.values()));k=int(np.argmax(arr[0,:,1]));d=arr[1:,k]-arr[1:,0]
    take=bool(k and np.all(d.mean(0)>0) and d[-1,1]>0 and np.median(d[:,1])>0)
    if take:save(2,'dispersion',s,te,np.mean(tests,axis=0)[:,k])
    (OUT/'dispersion_cv.json').write_text(json.dumps(dict(cv=rows,winner=k,accepted=take),indent=2))

"""Shrink conditional count overdispersion toward a global estimate across maturity levels."""
import json
import numpy as np
import pandas as pd
from scipy.special import digamma,gammaln
from sklearn.linear_model import LogisticRegression,PoissonRegressor
from sklearn.model_selection import StratifiedKFold,GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from apple_factors import matrices
from solve import inputs,OUT,save

if __name__=='__main__':
    tr,te,s=inputs(2);n=len(tr);y=tr.spoiled.to_numpy();df=pd.concat([tr.drop(columns='spoiled'),te],ignore_index=True)
    days=tr.storage_days.to_numpy();cold=(tr.temperature.to_numpy()<=6)&(days>=10);cnt=df.spots.to_numpy()
    cell=df.variety.astype(str)+'_'+(df.storage_days//10).astype(str)
    ratio=cell.iloc[n:].value_counts(normalize=True)/cell.iloc[:n][cold].value_counts(normalize=True)
    w=cell.iloc[:n].map(ratio).fillna(0).to_numpy()
    folds={str(i):list(StratifiedKFold(5,shuffle=True,random_state=i).split(tr,y)) for i in [1319,2531,4787]}
    folds['by_day']=list(GroupKFold(5).split(tr,y,days));rows={};tests=[]
    for key,splits in folds.items():
        oof=np.empty((n,3));nll=np.zeros((n,3))
        for a,b in splits:
            x,z,_=matrices(df,a);stable=np.delete(z,[6,-3,-1],axis=1)
            mu=PoissonRegressor(alpha=.02,max_iter=500).fit(stable[a],cnt[a]).predict(stable).clip(.04,100)
            delta=(cnt-mu)**2-mu
            global_phi=max(.02,delta[a].sum()/np.square(mu[a]).sum())
            tags=np.digitize(mu,np.quantile(mu[a],[.2,.4,.6,.8]))
            local=np.zeros(len(mu))
            for g in range(5):
                ix=a[tags[a]==g];den=np.sum(mu[ix]**2)
                local[tags==g]=max(.02,(delta[ix].sum()+.5*global_phi*den)/(1.5*den))
            pred=[]
            for j,frac in enumerate((0,.5,1)):
                shape=1/((1-frac)*global_phi+frac*local)
                rate=1+shape/mu;alpha=shape+cnt
                f=np.column_stack([alpha/rate,digamma(alpha)-np.log(rate)])
                f=.5*StandardScaler().fit(f[a]).transform(f)
                m=LogisticRegression(C=1,max_iter=1500).fit(np.column_stack([x[a],f[a]]),y[a])
                pred.append(m.predict_proba(np.column_stack([z,f]))[:,1])
                nll[b,j]=-(gammaln(alpha[b])-gammaln(shape[b])-gammaln(cnt[b]+1)+shape[b]*np.log(shape[b]/(mu[b]+shape[b]))+cnt[b]*np.log(mu[b]/(mu[b]+shape[b])))
            p=np.column_stack(pred);oof[b]=p[b];tests.append(p[n:])
        rows[key]=[[roc_auc_score(y[cold],p[cold]),roc_auc_score(y[cold],p[cold],sample_weight=w[cold]),nll[:,j].mean()] for j,p in enumerate(oof.T)]
    arr=np.array(list(rows.values()));k=int(np.argmax(arr[0,:,1]));d=arr[1:,k]-arr[1:,0]
    take=bool(k and np.all(d.mean(0)[:2]>0) and d[-1,1]>0 and d[:,2].mean()<0)
    if take:save(2,'adaptive_counts',s,te,np.mean(tests,axis=0)[:,k])
    result=dict(cv=rows,winner=k,accepted=take)
    (OUT/'adaptive_counts_cv.json').write_text(json.dumps(result,indent=2));print(result)

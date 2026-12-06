"""Use posterior uncertainty of latent spots for the threshold of visible damage."""
import json
import numpy as np
import pandas as pd
from scipy.special import digamma,polygamma,gammaincc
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
    wt=cell.iloc[:n].map(ratio).fillna(0).to_numpy()
    folds={str(i):list(StratifiedKFold(5,shuffle=True,random_state=i).split(tr,y)) for i in [1319,2531,4787]}
    folds['by_day']=list(GroupKFold(5).split(tr,y,days));rows={};tests=[]
    for key,splits in folds.items():
        oof=np.empty((n,3))
        for a,b in splits:
            x,z,_=matrices(df,a)
            stable=np.delete(z,[6,-3,-1],axis=1)
            mu=PoissonRegressor(alpha=.02,max_iter=500).fit(stable[a],cnt[a]).predict(stable).clip(.04,100)
            shape=1/max(.02,np.sum((cnt[a]-mu[a])**2-mu[a])/np.sum(mu[a]**2))
            alpha=shape+cnt;rate=1+shape/mu
            f=np.column_stack([alpha/rate,digamma(alpha)-np.log(rate)])
            f=.5*StandardScaler().fit(f[a]).transform(f)
            sigma=np.sqrt(polygamma(1,alpha))
            quantiles=np.quantile(cnt[a],[.5,.8])
            extra=np.column_stack([sigma,np.sqrt(alpha)/rate,*[gammaincc(alpha,q*rate) for q in quantiles]])
            extra=StandardScaler().fit(extra[a]).transform(extra)
            out=[]
            for w in [0,.05,.2]:
                xx=np.column_stack([x,f,w*extra]);zz=np.column_stack([z,f,w*extra])
                m=LogisticRegression(C=1,max_iter=1000).fit(xx[a],y[a]);out.append(m.predict_proba(zz)[:,1])
            p=np.column_stack(out);oof[b]=p[b];tests.append(p[n:])
        rows[key]=[[roc_auc_score(y[cold],p[cold]),roc_auc_score(y[cold],p[cold],sample_weight=wt[cold])] for p in oof.T]
    arr=np.array(list(rows.values()));k=int(np.argmax(arr[0,:,1]));d=arr[1:,k]-arr[1:,0]
    take=bool(k and np.all(d.mean(0)>0) and d[-1,1]>0 and np.median(d[:,1])>0)
    if take:save(2,'posterior',s,te,np.mean(tests,axis=0)[:,k])
    result=dict(cv=rows,winner=k,accepted=take)
    (OUT/'posterior_cv.json').write_text(json.dumps(result,indent=2));print(result)

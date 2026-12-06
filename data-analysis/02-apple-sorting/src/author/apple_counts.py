"""Infer defect intensity from noisy spot counts using a conditional Gamma-Poisson model."""
import json
import numpy as np
import pandas as pd
from scipy.special import digamma
from sklearn.linear_model import LogisticRegression,PoissonRegressor
from sklearn.model_selection import StratifiedKFold,GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from apple_factors import matrices
from solve import inputs,OUT,save


def posterior(z,count,a):
    independent=np.delete(z,[6,-3,-1],axis=1)
    model=PoissonRegressor(alpha=.02,max_iter=500).fit(independent[a],count[a])
    mu=np.clip(model.predict(independent),.04,100.)
    disp=max(.02,np.sum((count[a]-mu[a])**2-mu[a])/np.sum(mu[a]**2))
    shape=1/disp
    rate=1+shape/mu
    return np.column_stack([(shape+count)/rate,digamma(shape+count)-np.log(rate)])


if __name__=='__main__':
    tr,te,s=inputs(2);y=tr.spoiled.to_numpy();df=pd.concat([tr.drop(columns='spoiled'),te],ignore_index=True)
    count=df.spots.to_numpy();days=tr.storage_days.to_numpy();cold=(tr.temperature.to_numpy()<=6)&(days>=10)
    cell=df.variety.astype(str)+'_'+(df.storage_days//10).astype(str)
    ratios=cell.iloc[len(y):].value_counts(normalize=True)/cell.iloc[:len(y)][cold].value_counts(normalize=True)
    wt=cell.iloc[:len(y)].map(ratios).fillna(0).to_numpy()
    folds={str(i):list(StratifiedKFold(5,shuffle=True,random_state=i).split(tr,y)) for i in [1723,2011,9871]}
    folds['by_day']=list(GroupKFold(5).split(tr,y,days));rows={};tests=[]
    for key,splits in folds.items():
        oof=np.empty((len(y),3))
        for a,b in splits:
            x,z,_=matrices(df,a);latent=posterior(z,count,a)
            latent=StandardScaler().fit(latent[a]).transform(latent);ps=[]
            for weight in [0,.1,.5]:
                xx=np.column_stack([x,weight*latent]);zz=np.column_stack([z,weight*latent])
                m=LogisticRegression(C=1,max_iter=1000).fit(xx[a],y[a])
                ps.append(m.predict_proba(zz)[:,1])
            p=np.column_stack(ps);oof[b]=p[b];tests.append(p[len(y):])
        rows[key]=[[roc_auc_score(y[cold],p[cold]),roc_auc_score(y[cold],p[cold],sample_weight=wt[cold])] for p in oof.T]
    arr=np.array(list(rows.values()));k=int(np.argmax(arr[0,:,1]));d=arr[1:,k]-arr[1:,0]
    take=bool(k and np.all(d.mean(0)>0) and d[-1,1]>0 and np.median(d[:,1])>0)
    if take:save(2,'counts',s,te,np.mean(tests,axis=0)[:,k])
    result=dict(cv=rows,winner=k,accepted=take)
    (OUT/'counts_cv.json').write_text(json.dumps(result,indent=2));print(result)

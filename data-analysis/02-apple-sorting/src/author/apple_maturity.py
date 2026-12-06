"""Test whether the effect of defect intensity depends on a fruit's estimated maturity."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold,GroupKFold
from sklearn.metrics import roc_auc_score
from apple_factors import matrices
from apple_counts import posterior
from solve import inputs,OUT,save

if __name__=='__main__':
    tr,te,s=inputs(2);n=len(tr);y=tr.spoiled.to_numpy();df=pd.concat([tr.drop(columns='spoiled'),te],ignore_index=True)
    days=tr.storage_days.to_numpy();cold=(tr.temperature.to_numpy()<=6)&(days>=10);cnt=df.spots.to_numpy()
    cell=df.variety.astype(str)+'_'+(df.storage_days//10).astype(str)
    ratio=cell.iloc[n:].value_counts(normalize=True)/cell.iloc[:n][cold].value_counts(normalize=True)
    wt=cell.iloc[:n].map(ratio).fillna(0).to_numpy();controls=pd.get_dummies(df[['variety','storage_days']],dtype=float)
    folds={str(i):list(StratifiedKFold(5,shuffle=True,random_state=i).split(tr,y)) for i in [2293,8689,1759]}
    folds['by_day']=list(GroupKFold(5).split(tr,y,days));rows={};tests=[]
    for key,splits in folds.items():
        oof=np.empty((n,3))
        for a,b in splits:
            x,z,_=matrices(df,a);f=posterior(z,cnt,a);f=.5*StandardScaler().fit(f[a]).transform(f)
            obs=z[:,[3,4,5,-3,-2]];adj=obs-Ridge(alpha=2).fit(controls.iloc[a],obs[a]).predict(controls)
            adj=StandardScaler().fit(adj[a]).transform(adj)
            gm=GaussianMixture(n_components=2,n_init=2,covariance_type='full',reg_covar=.08,random_state=187,max_iter=150).fit(adj[a])
            resp=gm.predict_proba(adj)
            # Orient the maturity coordinate using the softer of the two means.
            axis=resp[:,np.argmin(gm.means_[:,0])]-.5
            states=.15*StandardScaler().fit(resp[a]).transform(resp)
            cross=axis[:,None]*np.column_stack([f,z[:,[-2,-3,0]]])
            cross=StandardScaler().fit(cross[a]).transform(cross);pred=[]
            for w in [0,.03,.1]:
                xx=np.column_stack([x,f,states,w*cross]);zz=np.column_stack([z,f,states,w*cross])
                m=LogisticRegression(C=1,max_iter=1000).fit(xx[a],y[a]);pred.append(m.predict_proba(zz)[:,1])
            p=np.column_stack(pred);oof[b]=p[b];tests.append(p[n:])
        rows[key]=[[roc_auc_score(y[cold],p[cold]),roc_auc_score(y[cold],p[cold],sample_weight=wt[cold])] for p in oof.T]
    arr=np.array(list(rows.values()));k=int(np.argmax(arr[0,:,1]));d=arr[1:,k]-arr[1:,0]
    take=bool(k and np.all(d.mean(0)>0) and d[-1,1]>0 and np.median(d[:,1])>0)
    if take:save(2,'maturity',s,te,np.mean(tests,axis=0)[:,k])
    result=dict(cv=rows,winner=k,accepted=take)
    (OUT/'maturity_cv.json').write_text(json.dumps(result,indent=2));print(result)

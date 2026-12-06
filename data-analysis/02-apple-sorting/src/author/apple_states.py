"""Estimate latent fruit condition jointly from variety-adjusted physiological measurements."""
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
    tr,te,s=inputs(2);y=tr.spoiled.to_numpy();df=pd.concat([tr.drop(columns='spoiled'),te],ignore_index=True)
    days=tr.storage_days.to_numpy();cold=(tr.temperature.to_numpy()<=6)&(days>=10);cnt=df.spots.to_numpy()
    cell=df.variety.astype(str)+'_'+(df.storage_days//10).astype(str)
    ratio=cell.iloc[len(y):].value_counts(normalize=True)/cell.iloc[:len(y)][cold].value_counts(normalize=True)
    w=cell.iloc[:len(y)].map(ratio).fillna(0).to_numpy()
    controls=pd.get_dummies(df[['variety','storage_days']],dtype=float)
    folds={str(i):list(StratifiedKFold(5,shuffle=True,random_state=i).split(tr,y)) for i in [1319,2531,4787]}
    folds['by_day']=list(GroupKFold(5).split(tr,y,days));rows={};tests=[]
    for key,splits in folds.items():
        oof=np.empty((len(y),3))
        for a,b in splits:
            x,z,_=matrices(df,a);f=posterior(z,cnt,a)
            f=.5*StandardScaler().fit(f[a]).transform(f)
            measurements=z[:,[3,4,5,-3,-2]]
            adj=measurements-Ridge(alpha=2).fit(controls.iloc[a],measurements[a]).predict(controls)
            adj=StandardScaler().fit(adj[a]).transform(adj)
            out=[]
            for k in [1,2,4]:
                state=np.zeros((len(z),1))
                if k>1:
                    gm=GaussianMixture(n_components=k,n_init=2,covariance_type='full',reg_covar=.08,random_state=187,max_iter=150)
                    state=gm.fit(adj[a]).predict_proba(adj)
                extra=.15*StandardScaler().fit(state[a]).transform(state)
                xx=np.column_stack([x,f,extra]);zz=np.column_stack([z,f,extra])
                m=LogisticRegression(C=1,max_iter=1500).fit(xx[a],y[a]);out.append(m.predict_proba(zz)[:,1])
            p=np.column_stack(out);oof[b]=p[b];tests.append(p[len(y):])
        rows[key]=[[roc_auc_score(y[cold],p[cold]),roc_auc_score(y[cold],p[cold],sample_weight=w[cold])] for p in oof.T]
        print(key,rows[key],flush=True)
    arr=np.array(list(rows.values()));k=int(np.argmax(arr[0,:,1]));d=arr[1:,k]-arr[1:,0]
    take=bool(k and np.all(d.mean(0)>0) and d[-1,1]>0 and np.median(d[:,1])>0)
    if take:save(2,'states',s,te,np.mean(tests,axis=0)[:,k])
    (OUT/'states_cv.json').write_text(json.dumps(dict(cv=rows,winner=k,accepted=take),indent=2))

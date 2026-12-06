"""Explore disagreement between gas measurements and the visible condition of the fruit."""
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.model_selection import StratifiedKFold,GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from apple_counts import posterior
from apple_factors import matrices
from solve import inputs,OUT,save

if __name__=='__main__':
    tr,te,s=inputs(2);n=len(tr);y=tr.spoiled.to_numpy();df=pd.concat([tr.drop(columns='spoiled'),te],ignore_index=True)
    days=tr.storage_days.to_numpy();cold=(tr.temperature.to_numpy()<=6)&(days>=10);cnt=df.spots.to_numpy()
    cell=df.variety.astype(str)+'_'+(df.storage_days//10).astype(str)
    ratio=cell.iloc[n:].value_counts(normalize=True)/cell.iloc[:n][cold].value_counts(normalize=True)
    wt=cell.iloc[:n].map(ratio).fillna(0).to_numpy()
    confirm='--confirm' in sys.argv
    seeds=[953,1657,6337] if confirm else [1319,2531,4787]
    folds={str(i):list(StratifiedKFold(5,shuffle=True,random_state=i).split(tr,y)) for i in seeds}
    folds['by_day']=list(GroupKFold(5).split(tr,y,days));rows={};tests=[]
    for key,splits in folds.items():
        oof=np.empty((n,3))
        for a,b in splits:
            x,z,_=matrices(df,a)
            f=posterior(z,cnt,a);f=.5*StandardScaler().fit(f[a]).transform(f)
            xx=np.column_stack([x,f]);zz=np.column_stack([z,f])
            stable=np.delete(z,[-2,-1],axis=1)
            expected=Ridge(alpha=5).fit(stable[a],z[a,-2]).predict(stable)
            diff=z[:,-2]-expected
            dn=diff/max(.01,diff[a].std())
            h=np.column_stack([np.abs(dn),np.maximum(0,dn-1),np.maximum(0,-dn-1),dn/(1+cnt),dn*expected])
            h=StandardScaler().fit(h[a]).transform(h)
            out=[]
            for weight in (0,.04,.15):
                xt=np.column_stack([xx,h*weight]);xv=np.column_stack([zz,h*weight])
                m=LogisticRegression(C=1,max_iter=1000).fit(xt[a],y[a])
                out.append(m.predict_proba(xv)[:,1])
            p=np.column_stack(out);oof[b]=p[b];tests.append(p[n:])
        rows[key]=[[roc_auc_score(y[cold],p[cold]),roc_auc_score(y[cold],p[cold],sample_weight=wt[cold])] for p in oof.T]
    arr=np.array(list(rows.values()));k=1 if confirm else int(np.argmax(arr[0,:,1]));d=arr[1:,k]-arr[1:,0]
    take=bool(k and np.all(d.mean(0)>0) and d[-1,1]>0 and np.median(d[:,1])>0)
    if take:save(2,'gas_weak' if confirm else 'disagreement',s,te,np.mean(tests,axis=0)[:,k])
    result=dict(cv=rows,winner=k,accepted=take)
    (OUT/('gas_weak_cv.json' if confirm else 'disagreement_cv.json')).write_text(json.dumps(result,indent=2));print(result)

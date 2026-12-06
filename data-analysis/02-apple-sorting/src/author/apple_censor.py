"""Recover the latent colour measurement at the scanner's 0/100 percent boundaries."""
import json
import numpy as np
import pandas as pd
from scipy.special import log_ndtr
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import GroupKFold,StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from apple_factors import matrices
from solve import inputs, OUT, save


def conditional_colour(z,red,a):
    # Iteratively replace censored values by their truncated-normal conditional expectation.
    c=np.delete(z,[5,-1],axis=1)
    lo=red==0;hi=red==100
    latent=red.copy();sigma=np.std(red[a])
    for _ in range(18):
        reg=Ridge(alpha=5).fit(c[a],latent[a])
        mu=reg.predict(c)
        sd=np.maximum(sigma,1)
        lower=(0-mu[lo])/sd;upper=(100-mu[hi])/sd
        l=np.exp(-.5*lower**2-.5*np.log(2*np.pi)-log_ndtr(lower))
        r=np.exp(-.5*upper**2-.5*np.log(2*np.pi)-log_ndtr(-upper))
        latent[lo]=mu[lo]-sd*l;latent[hi]=mu[hi]+sd*r
        second=(latent-mu)**2
        second[lo]=sd**2*(1-lower*l);second[hi]=sd**2*(1+upper*r)
        sigma=np.sqrt(max(1,np.mean(second[a])))
    return latent


if __name__=='__main__':
    tr,te,s=inputs(2);y=tr.spoiled.to_numpy();df=pd.concat([tr.drop(columns='spoiled'),te],ignore_index=True)
    red=df.red_share.to_numpy(dtype=float);days=tr.storage_days.to_numpy()
    cold=(tr.temperature.to_numpy()<=6)&(days>=10)
    cell=df.variety.astype(str)+'_'+(df.storage_days//10).astype(str)
    ratios=cell.iloc[len(y):].value_counts(normalize=True)/cell.iloc[:len(y)][cold].value_counts(normalize=True)
    wt=cell.iloc[:len(y)].map(ratios).fillna(0).to_numpy()
    folds={str(i):list(StratifiedKFold(5,shuffle=True,random_state=i).split(tr,y)) for i in [1723,2011,9871]}
    folds['by_day']=list(GroupKFold(5).split(tr,y,days));rows={};tests=[]
    for key,splits in folds.items():
        oof=np.empty((len(y),3))
        for a,b in splits:
            x,z,_=matrices(df,a);latent=conditional_colour(z,red,a);out=[]
            for w in [0,.5,1]:
                xx=x.copy();zz=z.copy()
                corrected=(1-w)*red+w*latent
                col=StandardScaler().fit(corrected[a,None]).transform(corrected[:,None]).ravel()
                xx[:,5]=col;zz[:,5]=col
                m=LogisticRegression(C=1,max_iter=1000).fit(xx[a],y[a]);out.append(m.predict_proba(zz)[:,1])
            probs=np.column_stack(out);oof[b]=probs[b];tests.append(probs[len(y):])
        rows[key]=[[roc_auc_score(y[cold],p[cold]),roc_auc_score(y[cold],p[cold],sample_weight=wt[cold])] for p in oof.T]
    arr=np.array(list(rows.values()));k=int(np.argmax(arr[0,:,1]));d=arr[1:,k]-arr[1:,0]
    take=bool(k and d[:,1].mean()>0 and np.median(d[:,1])>0 and d[-1,1]>=0 and d[:,0].mean()>0)
    if take:save(2,'censor',s,te,np.mean(tests,axis=0)[:,k])
    result=dict(cv=rows,winner=k,accepted=take)
    (OUT/'censor_cv.json').write_text(json.dumps(result,indent=2));print(result)

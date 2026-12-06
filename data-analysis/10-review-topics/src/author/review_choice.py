"""Conditional softmax across topics, sharing expert reliability across classes."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from reviews_stack import inputs,save,features,load,OUT,CACHE


def choice(logs,y,a,b):
    centered=logs-logs.mean(axis=1,keepdims=True)
    maxgap=logs-logs.max(axis=1,keepdims=True)
    z=np.concatenate([centered, maxgap, np.exp(logs), (maxgap==0).astype(float)],axis=2)
    z=(z-z[a].mean((0,1)))/np.maximum(z[a].std((0,1)),.1)
    n,k,f=z.shape
    def unpack(w):
        return w[:f][None,:]+.35*w[f:f+k*f].reshape(k,f),w[-k:]
    def fun(w):
        slopes,intercepts=unpack(w)
        h=(z[a]*slopes).sum(2)+intercepts
        d=softmax(h,axis=1)-np.eye(k)[y[a]]
        partial=np.einsum('nk,nkf->kf',d,z[a])
        grad=np.r_[partial.sum(0),.35*partial.ravel(),d.sum(0)]
        penalty=np.full(len(w),15.);penalty[-k:]=1.
        cost=(logsumexp(h,axis=1)-h[np.arange(len(a)),y[a]]).sum()+.5*(penalty*w)@w
        return cost,grad+penalty*w
    res=minimize(fun,np.zeros(f+k*f+k),method='L-BFGS-B',jac=True,options={'maxiter':350,'ftol':1e-9})
    assert res.success,res.message
    slopes,bias=unpack(res.x)
    return softmax((z[b]*slopes).sum(2)+bias,axis=1)


if __name__=='__main__':
    tr,te,s=inputs(10);y=tr.topic.to_numpy();n=len(y)
    x,_=features(pd.concat([tr,te]))
    old=np.column_stack([x[:,:6],load('k_q8e1'),x[:,6:36],x[:,42:48]])
    logs=np.stack([x[:,:6],load('k_q8e1'),load('k_ya1'),load('k_tl1'),load('k_ya2'),load('k_tl2'),load('l_q4b1'),load('k_q4bk'),x[:,42:48]],axis=2)
    def predict(a,b):
        base=LogisticRegression(C=.01,max_iter=3000).fit(old[a],y[a]).predict_proba(old[b])
        new=choice(logs,y,a,b)
        return base,.5*(base+new),new
    folds={str(k):list(StratifiedKFold(5,shuffle=True,random_state=k).split(tr,y)) for k in (0,2753,5227,7703)}
    folds['rubrics']=list(StratifiedGroupKFold(5,shuffle=True,random_state=93).split(tr,y,tr.rubrics.fillna('')))
    rows={}
    for key,splits in folds.items():
        hits=np.zeros(3)
        for a,b in splits:
            for i,p in enumerate(predict(a,b)):hits[i]+=(p.argmax(1)==y[b]).sum()
        rows[key]=(hits/n).tolist();print(key,rows[key],flush=True)
    arr=np.array(list(rows.values()))
    # Keep the pre-specified 50/50 blend only on cross-split improvement.
    better=arr[:,1]-arr[:,0]
    take=bool(better[1:].mean()>.001 and np.median(better)>0 and better[-1]>=0)
    if take:
        p=predict(np.arange(n),np.arange(n,len(x)))
        assert np.array_equal(p[0].argmax(1),pd.read_csv(CACHE.parent/'submission.csv').set_index('id').loc[te.id].topic)
        save(10,'choice',s,te,p[1].argmax(1))
    (OUT/'choice_cv.json').write_text(json.dumps(dict(cv=rows,accepted=take),indent=2))

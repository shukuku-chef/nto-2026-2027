"""Fit a bounded multiclass loss for reviews with potentially ambiguous teacher labels."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from reviews_stack import inputs,save,features,load,CACHE,OUT


def robust(x,y,a,b,ref,q):
    center=x[a].mean(0)
    z=np.column_stack([x-center,np.ones(len(x))]);d=z.shape[1]
    onehot=np.eye(6)[y[a]]
    def fun(w):
        mat=w.reshape(6,d)
        p=softmax(z[a]@mat.T,axis=1);mass=np.maximum(p[np.arange(len(a)),y[a]],1e-10)**q
        err=(p-onehot)*mass[:,None]
        penalty=mat.copy();penalty[:,-1]=0
        return (1-mass).sum()/q+50*np.sum(penalty**2),(err.T@z[a]+100*penalty).ravel()
    w=np.column_stack([ref.coef_,ref.intercept_+ref.coef_@center]).ravel()
    r=minimize(fun,w,jac=True,method='L-BFGS-B',options={'maxiter':1200,'ftol':1e-8})
    assert r.success,r.message
    return softmax(z[b]@r.x.reshape(6,d).T,axis=1)


if __name__=='__main__':
    tr,te,s=inputs(10);n=len(tr);y=tr.topic.to_numpy();x,_=features(pd.concat([tr,te]))
    xx=np.column_stack([x[:,:6],load('k_q8e1'),x[:,6:36],x[:,42:48]])
    def predict(a,b):
        m=LogisticRegression(C=.01,max_iter=3000).fit(xx[a],y[a]);base=m.predict_proba(xx[b])
        return [base]+[.5*base+.5*robust(xx,y,a,b,m,q) for q in (.25,.5)]
    cv={str(k):list(StratifiedKFold(5,shuffle=True,random_state=k).split(tr,y)) for k in (0,4933,9751,5861)}
    cv['rubrics']=list(StratifiedGroupKFold(5,shuffle=True,random_state=93).split(tr,y,tr.rubrics.fillna('')))
    rows={}
    for key,sp in cv.items():
        hits=np.zeros(3)
        for a,b in sp:
            for i,p in enumerate(predict(a,b)):hits[i]+=(p.argmax(1)==y[b]).sum()
        rows[key]=(hits/n).tolist();print(key,rows[key],flush=True)
    arr=np.array(list(rows.values()));k=int(np.argmax(arr[0]));d=arr[1:,k]-arr[1:,0]
    take=bool(k and d.mean()>=.001 and np.median(d)>.0005 and d[-1]>=0)
    if take:
        p=predict(np.arange(n),np.arange(n,len(x)))
        assert np.array_equal(p[0].argmax(1),pd.read_csv(CACHE.parent/'submission.csv').set_index('id').loc[te.id].topic)
        save(10,'robust_loss',s,te,p[k].argmax(1))
    (OUT/'robust_loss_cv.json').write_text(json.dumps(dict(cv=rows,winner=k,accepted=take),indent=2))

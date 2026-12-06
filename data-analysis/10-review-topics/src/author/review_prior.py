"""Shrink the expert-by-class coefficient matrices toward a common diagonal log pool."""
import json
import numpy as np
import pandas as pd
from scipy.special import softmax,logsumexp
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from reviews_stack import inputs,save,features,load,OUT,CACHE


def fit_structured(logs,y,a,b,shrink):
    x=logs.reshape(len(logs),-1);mu=x[a].mean(0)
    z=x-mu;u=z[a];experts=logs.shape[1];onehot=np.eye(6)[y[a]]
    target=np.tile(np.eye(6)/experts,(1,experts))
    reg=np.tile(np.where(np.eye(6)>0,35.,shrink),(1,experts))
    def fun(w):
        mat=w[:-6].reshape(6,-1);h=u@mat.T+w[-6:];d=softmax(h,axis=1)-onehot
        diff=mat-target
        loss=(logsumexp(h,axis=1)-h[np.arange(len(a)),y[a]]).sum()+.5*(reg*diff**2).sum()
        return loss,np.r_[(d.T@u+reg*diff).ravel(),d.sum(0)]
    opt=minimize(fun,np.r_[target.ravel(),np.zeros(6)],jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-9})
    assert opt.success,opt.message
    return softmax(z[b]@opt.x[:-6].reshape(6,-1).T+opt.x[-6:],axis=1)


if __name__=='__main__':
    tr,te,s=inputs(10);n=len(tr);y=tr.topic.to_numpy();x,_=features(pd.concat([tr,te]))
    old=np.column_stack([x[:,:6],load('k_q8e1'),x[:,6:36],x[:,42:48]])
    blocks=np.stack([*np.moveaxis(old.reshape(len(old),-1,6),1,0),load('k_q4bk')],axis=1)
    def pred(a,b):
        base=LogisticRegression(C=.01,max_iter=3000).fit(old[a],y[a]).predict_proba(old[b])
        return [base]+[(base+fit_structured(blocks,y,a,b,reg))*.5 for reg in [150.,600.]]
    cv={str(k):list(StratifiedKFold(5,shuffle=True,random_state=k).split(tr,y)) for k in [0,6749,4349,1153]}
    cv['rubrics']=list(StratifiedGroupKFold(5,shuffle=True,random_state=93).split(tr,y,tr.rubrics.fillna('')))
    rows={}
    for key,folds in cv.items():
        hits=np.zeros(3)
        for a,b in folds:
            for i,p in enumerate(pred(a,b)):hits[i]+=(p.argmax(1)==y[b]).sum()
        rows[key]=(hits/n).tolist();print(key,rows[key],flush=True)
    arr=np.array(list(rows.values()));k=int(np.argmax(arr[0]));d=arr[1:,k]-arr[1:,0]
    take=bool(k and d.mean()>.00075 and (d>=0).sum()>=3 and d[-1]>=0)
    if take:
        p=pred(np.arange(n),np.arange(n,len(x)))
        assert np.array_equal(p[0].argmax(1),pd.read_csv(CACHE.parent/'submission.csv').set_index('id').loc[te.id].topic)
        save(10,'prior',s,te,p[k].argmax(1))
    (OUT/'prior_cv.json').write_text(json.dumps(dict(cv=rows,winner=k,accepted=take),indent=2))

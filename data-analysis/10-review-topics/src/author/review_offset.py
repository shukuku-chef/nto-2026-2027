"""Learn review-dependent corrections to the reproduced incumbent's log-odds."""
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from reviews_stack import inputs, save, OUT, CACHE, features, load


def corrections(embedding, base, a, y, strength):
    # Higher uncertainty gives the correction more influence.
    e=embedding-embedding[a].mean(axis=0)
    e/=np.maximum(np.linalg.norm(e,axis=1,keepdims=True),1e-8)
    logp=np.log(np.maximum(base,1e-9))
    entropy=-(base*logp).sum(1,keepdims=True)
    z=e*(.3+entropy)
    u=z[a]; offset=logp[a]
    labels=np.eye(6)[y[a]]
    def objective(w):
        mat=w.reshape(z.shape[1],6)
        h=offset+u@mat
        loss=(logsumexp(h,axis=1)-h[np.arange(len(a)),y[a]]).sum()+strength*(w@w)/2
        grad=u.T@(softmax(h,axis=1)-labels)+strength*mat
        return loss,grad.ravel()
    res=minimize(objective,np.zeros(z.shape[1]*6),jac=True,method="L-BFGS-B",options={"maxiter":100})
    assert res.success
    return softmax(logp+z@res.x.reshape(z.shape[1],6),axis=1)


if __name__=="__main__":
    tr,te,sample=inputs(10); y=tr.topic.to_numpy()
    x,_=features(pd.concat([tr,te]))
    old=np.column_stack([x[:,:6],load("k_q8e1"),x[:,6:36],x[:,42:48]])
    e=np.load(CACHE/"emb_bgem3.npy").astype(float)
    names=["champion","strong","weak"]
    def pred(a):
        p=LogisticRegression(C=.01,max_iter=3000).fit(old[a],y[a]).predict_proba(old)
        return [p]+[corrections(e,p,a,y,s) for s in [2,10]]
    rows={}
    for seed in [0,2333,7901,8597]:
        hits=np.zeros(len(names))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y):
            for i,p in enumerate(pred(a)):hits[i]+=(p[b].argmax(1)==y[b]).sum()
        rows[seed]=(hits/len(y)).tolist()
    win=np.argmax(rows[0]).item()
    take=bool(win and all(r[win]>r[0] for r in rows.values()) and np.mean([r[win]-r[0] for r in rows.values()])>.001)
    if take:
        save(10,"offset",sample,te,pred(np.arange(len(y)))[win][len(y):].argmax(1))
    result=dict(cv=rows,selected=names[win],accepted=take)
    (OUT/"offset_cv.json").write_text(json.dumps(result,indent=2));print(result)

"""Calibrate close topic pairs with partial pooling over training reviews."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from reviews_stack import inputs,save,features,load,OUT,CACHE


def adjust(base,experts,y,a,b,strength):
    top=np.sort(np.argsort(base,axis=1)[:,-2:],axis=1)
    pred=base[b].copy()
    for lo in range(6):
        for hi in range(lo+1,6):
            group=(top[:,0]==lo)&(top[:,1]==hi)
            train=a[group[a]&np.isin(y[a],[lo,hi])]
            test=group[b]
            if len(train)<15 or not test.any():continue
            ratio=np.log(np.maximum(base[:,hi],1e-9)/np.maximum(base[:,lo],1e-9))
            gap=experts[:,:,hi]-experts[:,:,lo]
            # Compare how the individual judges see exactly these two candidate topics.
            u=np.column_stack([np.ones(len(base)),ratio.clip(-4,4),np.sign(gap).mean(1),np.std(gap,axis=1)/4])
            train_y=(y[train]==hi).astype(float)
            # Decisions near a tie have the greatest effect on accuracy.
            weights=1/(1+.2*np.abs(ratio[train]))
            def loss(w):
                h=ratio[train]+u[train]@w
                err=(expit(h)-train_y)*weights
                return (weights*(np.logaddexp(0,h)-h*train_y)).sum()+strength*(w@w)/2,u[train].T@err+strength*w
            fit=minimize(loss,np.zeros(u.shape[1]),jac=True,method='L-BFGS-B')
            ids=b[test];p=expit(ratio[ids]+u[ids]@fit.x);mass=pred[test,lo]+pred[test,hi]
            pred[test,hi]=mass*p;pred[test,lo]=mass*(1-p)
    return pred


if __name__=='__main__':
    tr,te,s=inputs(10);n=len(tr);y=tr.topic.to_numpy();x,_=features(pd.concat([tr,te]))
    old=np.column_stack([x[:,:6],load('k_q8e1'),x[:,6:36],x[:,42:48]])
    ex=old.reshape(len(old),-1,6)
    def pred(a,b):
        m=LogisticRegression(C=.01,max_iter=3000).fit(old[a],y[a]);p=m.predict_proba(old)
        return [p[b]]+[adjust(p,ex,y,a,b,prior) for prior in (40,160)]
    folds={str(k):list(StratifiedKFold(5,shuffle=True,random_state=k).split(tr,y)) for k in (0,3163,4111,7963)}
    folds['rubrics']=list(StratifiedGroupKFold(5,shuffle=True,random_state=93).split(tr,y,tr.rubrics.fillna('')))
    rows={}
    for key,splits in folds.items():
        hits=np.zeros(3)
        for a,b in splits:
            for i,p in enumerate(pred(a,b)):hits[i]+=(p.argmax(1)==y[b]).sum()
        rows[key]=(hits/n).tolist();print(key,rows[key],flush=True)
    arr=np.array(list(rows.values()));k=int(np.argmax(arr[0]));d=arr[1:,k]-arr[1:,0]
    take=bool(k and d.mean()>.00075 and d[-1]>=0 and np.median(d)>0)
    if take:
        p=pred(np.arange(n),np.arange(n,len(x)))
        assert np.array_equal(p[0].argmax(1),pd.read_csv(CACHE.parent/'submission.csv').set_index('id').loc[te.id].topic)
        save(10,'duel',s,te,p[k].argmax(1))
    (OUT/'duel_cv.json').write_text(json.dumps(dict(cv=rows,winner=k,accepted=take),indent=2))

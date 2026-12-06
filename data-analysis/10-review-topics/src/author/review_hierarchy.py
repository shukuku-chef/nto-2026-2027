"""Decompose restaurant topics into grouped decisions and a service/wait distinction."""
import json
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from reviews_stack import inputs,save,features,load,CACHE,OUT


def hierarchical(logs,y,a,b):
    # Price, food and ambience are singletons. Service and waiting share an operational cause.
    groups=[[0],[1,4],[2],[3],[5]]
    mapping=np.array([next(i for i,g in enumerate(groups) if c in g) for c in range(6)])
    coarse=np.stack([logsumexp(logs[:,:,g],axis=2) for g in groups],axis=2).reshape(len(logs),-1)
    m=LogisticRegression(C=.015,max_iter=3000).fit(coarse[a],mapping[y[a]])
    pg=m.predict_proba(coarse[b]);out=np.zeros((len(b),6))
    for j,g in enumerate(groups):
        if len(g)==1:
            out[:,g[0]]=pg[:,j];continue
        contrast=logs[:,:,g[0]]-logs[:,:,g[1]]
        member=a[np.isin(y[a],g)]
        cond=LogisticRegression(C=.02,max_iter=3000).fit(contrast[member],y[member]).predict_proba(contrast[b])
        out[:,g]=pg[:,j,None]*cond
    return out


if __name__=='__main__':
    tr,te,s=inputs(10);n=len(tr);y=tr.topic.to_numpy();x,_=features(pd.concat([tr,te]))
    old=np.column_stack([x[:,:6],load('k_q8e1'),x[:,6:36],x[:,42:48]])
    logs=np.stack([*np.moveaxis(old.reshape(len(old),-1,6),1,0),load('k_q4bk'),load('k_q4bc')],axis=1)
    def predict(a,b):
        p=LogisticRegression(C=.01,max_iter=3000).fit(old[a],y[a]).predict_proba(old[b])
        q=hierarchical(logs,y,a,b)
        return p,.5*(p+q),q
    cv={str(k):list(StratifiedKFold(5,shuffle=True,random_state=k).split(tr,y)) for k in (0,4933,9751,5861)}
    cv['rubrics']=list(StratifiedGroupKFold(5,shuffle=True,random_state=93).split(tr,y,tr.rubrics.fillna('')))
    rows={}
    for key,sp in cv.items():
        hits=np.zeros(3)
        for a,b in sp:
            for i,p in enumerate(predict(a,b)):hits[i]+=(p.argmax(1)==y[b]).sum()
        rows[key]=(hits/n).tolist();print(key,rows[key],flush=True)
    arr=np.array(list(rows.values()));d=arr[:,1]-arr[:,0]
    take=bool(d.mean()>=.001 and np.median(d)>.0005 and d[-1]>=0)
    if take:
        p=predict(np.arange(n),np.arange(n,len(x)))
        assert np.array_equal(p[0].argmax(1),pd.read_csv(CACHE.parent/'submission.csv').set_index('id').loc[te.id].topic)
        save(10,'hierarchy',s,te,p[1].argmax(1))
    (OUT/'hierarchy_cv.json').write_text(json.dumps(dict(cv=rows,accepted=take),indent=2))

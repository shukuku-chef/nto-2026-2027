"""Average structural priors and exchangeable checkpoints; audit contiguous ID blocks."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold,StratifiedKFold,StratifiedGroupKFold
from reviews_stack import inputs,save,features,load,OUT,CACHE
from review_prior import fit_structured

if __name__=='__main__':
    tr,te,s=inputs(10);n=len(tr);y=tr.topic.to_numpy();x,_=features(pd.concat([tr,te]))
    old=np.column_stack([x[:,:6],load('k_q8e1'),x[:,6:36],x[:,42:48]])
    blocks=np.stack([*np.moveaxis(old.reshape(len(old),-1,6),1,0),load('k_q4bk')],axis=1)
    replica=np.column_stack([x[:,:6],load('k_q8e1'),x[:,6:30],load('k_q4bk'),x[:,42:48]])
    def pred(a,b):
        p=LogisticRegression(C=.01,max_iter=3000).fit(old[a],y[a]).predict_proba(old[b])
        pm=fit_structured(blocks,y,a,b,600.)
        paired=LogisticRegression(C=.005,max_iter=3000).fit(np.vstack([old[a],replica[a]]),np.tile(y[a],2))
        pr=(paired.predict_proba(old[b])+paired.predict_proba(replica[b]))/2
        return p,(p+pm+pr)/3
    seq=np.argsort(tr.id.to_numpy())
    cv={'id_blocks':[(seq[a],seq[b]) for a,b in KFold(5).split(seq)]}
    cv.update({str(k):list(StratifiedKFold(5,shuffle=True,random_state=k).split(tr,y)) for k in [0,5437,8081]})
    cv['rubrics']=list(StratifiedGroupKFold(5,shuffle=True,random_state=93).split(tr,y,tr.rubrics.fillna('')))
    rows={}
    for key,folds in cv.items():
        hits=np.zeros(2)
        for a,b in folds:
            for i,p in enumerate(pred(a,b)):hits[i]+=(p.argmax(1)==y[b]).sum()
        rows[key]=(hits/n).tolist();print(key,rows[key],flush=True)
    arr=np.array(list(rows.values()));d=arr[:,1]-arr[:,0]
    take=bool(d[0]>0 and d[-1]>=0 and d.mean()>.00075)
    if take:
        p=pred(np.arange(n),np.arange(n,len(x)))
        assert np.array_equal(p[0].argmax(1),pd.read_csv(CACHE.parent/'submission.csv').set_index('id').loc[te.id].topic)
        save(10,'stable',s,te,p[1].argmax(1))
    (OUT/'stable_cv.json').write_text(json.dumps(dict(cv=rows,accepted=take),indent=2))

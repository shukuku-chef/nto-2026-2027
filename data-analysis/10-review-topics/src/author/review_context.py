"""Conditional calibration by review length and visitor rating."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from reviews_stack import inputs,save,features,load,OUT,CACHE

if __name__=='__main__':
    tr,te,s=inputs(10);y=tr.topic.to_numpy();n=len(y)
    frame=pd.concat([tr,te])
    x,_=features(frame)
    old=np.column_stack([x[:,:6],load('k_q8e1'),x[:,6:36],x[:,42:48]])
    blocks=old.reshape(len(x),-1,6)
    mean=blocks.mean(1)
    margin=mean-mean.max(1,keepdims=True)
    rating=((frame.rating.to_numpy()-3)/2).clip(-1,1)
    length=np.log1p(frame.text.str.split().str.len().to_numpy())
    def predict(a,b):
        ln=(length-np.median(length[a]))/(length[a].std()+1e-6)
        mood=np.stack([rating,rating**2,ln.clip(-2,2)],axis=1)
        context=np.column_stack([mood,(margin[:,:,None]*mood[:,None,:]).reshape(len(y)+len(te),-1)])
        out=[]
        for weight in [0,.25,.75]:
            f=old if not weight else np.column_stack([old,context*weight])
            out.append(LogisticRegression(C=.01,max_iter=3000).fit(f[a],y[a]).predict_proba(f[b]))
        return out
    folds={str(k):list(StratifiedKFold(5,shuffle=True,random_state=k).split(tr,y)) for k in [0,2357,6701,9041]}
    folds['rubrics']=list(StratifiedGroupKFold(5,shuffle=True,random_state=93).split(tr,y,tr.rubrics.fillna('')))
    rows={}
    for key,splits in folds.items():
        hits=np.zeros(3)
        for a,b in splits:
            for i,p in enumerate(predict(a,b)):hits[i]+=(p.argmax(1)==y[b]).sum()
        rows[key]=(hits/n).tolist();print(key,rows[key],flush=True)
    k=int(np.argmax(rows['0']));arr=np.array(list(rows.values()));d=arr[1:,k]-arr[1:,0]
    take=bool(k and np.all(d>=0) and d.mean()>=.00075)
    if take:
        ps=predict(np.arange(n),np.arange(n,len(x)))
        assert np.array_equal(ps[0].argmax(1),pd.read_csv(CACHE.parent/'submission.csv').set_index('id').loc[te.id].topic)
        save(10,'context',s,te,ps[k].argmax(1))
    (OUT/'context_cv.json').write_text(json.dumps(dict(cv=rows,winner=k,accepted=take),indent=2))

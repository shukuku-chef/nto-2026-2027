"""Replace a single Qwen checkpoint by two exchangeable replicates during fitting."""
import json
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from reviews_stack import inputs,save,load,features,OUT,CACHE

if __name__=='__main__':
    tr,te,s=inputs(10);y=tr.topic.to_numpy();n=len(y)
    x,_=features(pd.concat([tr,te]))
    shared=np.column_stack([x[:,:6],load('k_q8e1'),x[:,6:30]])
    versions=[np.column_stack([shared,load(name),x[:,42:48]]) for name in ('l_q4b1','k_q4bk','k_q4bc')]
    def predict(a,b):
        old=LogisticRegression(C=.01,max_iter=3000).fit(versions[0][a],y[a]).predict_proba(versions[0][b])
        out=[old]
        for members in (versions[:2],versions):
            train=np.concatenate([m[a] for m in members])
            model=LogisticRegression(C=.01/len(members),max_iter=3000).fit(train,np.tile(y[a],len(members)))
            # Average probabilities after inference to preserve each replica's confidence.
            ensemble=np.mean([model.predict_proba(m[b]) for m in members],axis=0)
            out.append(ensemble)
        return out
    folds={str(seed):list(StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y)) for seed in [0,2371,7499,6073]}
    folds['rubrics']=list(StratifiedGroupKFold(5,shuffle=True,random_state=93).split(tr,y,tr.rubrics.fillna('')))
    rows={}
    for key,splits in folds.items():
        hits=np.zeros(3)
        for a,b in splits:
            for i,p in enumerate(predict(a,b)):hits[i]+=(p.argmax(1)==y[b]).sum()
        rows[key]=(hits/n).tolist();print(key,rows[key],flush=True)
    k=int(np.argmax(rows['0']));arr=np.array(list(rows.values()))
    take=bool(k and np.all(arr[1:,k]>=arr[1:,0]) and (arr[1:,k]-arr[1:,0]).mean()>.001)
    if take:
        scores=predict(np.arange(n),np.arange(n,len(x)))
        champion=pd.read_csv(CACHE.parent/'submission.csv').set_index('id').loc[te.id].topic
        assert np.array_equal(champion,scores[0].argmax(1))
        save(10,'replica',s,te,scores[k].argmax(1))
    (OUT/'replica_cv.json').write_text(json.dumps(dict(cv=rows,winner=k,accepted=take),indent=2))

"""Compare downloaded Kaggle OOF predictions against the reproduced Datanto incumbent."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from reviews_stack import inputs,save,features,load,OUT,CACHE

if __name__=='__main__':
    folder=Path(__file__).with_name('kaggle_fusion_output')
    tr,te,s=inputs(10);n=len(tr);y=tr.topic.to_numpy()
    x,_=features(pd.concat([tr,te]))
    old=np.column_stack([x[:,:6],load('k_q8e1'),x[:,6:36],x[:,42:48]])
    folds={str(k):list(StratifiedKFold(5,shuffle=True,random_state=k).split(tr,y)) for k in (0,7351,1951)}
    folds['rubrics']=list(StratifiedGroupKFold(5,shuffle=True,random_state=93).split(tr,y,tr.rubrics.fillna('')))
    rows={}
    for key,sp in folds.items():
        remote=np.load(folder/f'fusion_{key}.npz')
        assert np.array_equal(remote['ids'],tr.id)
        network=remote['oof']
        assert network.shape==(n,6) and np.isfinite(network).all() and np.allclose(network.sum(1),1,atol=1e-4)
        base=np.zeros((n,6))
        for a,b in sp:
            base[b]=LogisticRegression(C=.01,max_iter=3000).fit(old[a],y[a]).predict_proba(old[b])
        blend=.5*(base+network)
        rows[key]=[np.mean(base.argmax(1)==y),np.mean(blend.argmax(1)==y),log_loss(y,base),log_loss(y,blend)]
    arr=np.array(list(rows.values()));delta=arr[:,1]-arr[:,0]
    take=bool(delta.mean()>=.001 and delta[-1]>=0 and np.median(delta)>0 and arr[:,3].mean()<arr[:,2].mean())
    if take:
        data=np.load(folder/'fusion_test.npz')
        assert np.array_equal(data['ids'],te.id) and np.allclose(data['test'].sum(1),1,atol=1e-4)
        p=LogisticRegression(C=.01,max_iter=3000).fit(old[:n],y).predict_proba(old[n:])
        assert np.array_equal(p.argmax(1),pd.read_csv(CACHE.parent/'submission.csv').set_index('id').loc[te.id].topic)
        save(10,'fusion',s,te,(p+data['test']).argmax(1))
    result=dict(cv=rows,accepted=take)
    (OUT/'fusion_final_cv.json').write_text(json.dumps(result,indent=2));print(result)

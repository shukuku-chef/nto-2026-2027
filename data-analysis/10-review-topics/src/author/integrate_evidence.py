"""Assess the Kaggle CNN as an independent source of evidence on frozen folds."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from reviews_stack import inputs,save,OUT,CACHE,features,load
from pathlib import Path

if __name__=='__main__':
    tr,te,s=inputs(10);y=tr.topic.to_numpy();n=len(y)
    with np.load(Path(__file__).with_name('kaggle_output')/'evidence.npz') as z:
        assert np.array_equal(z['train_ids'],tr.id) and np.array_equal(z['test_ids'],te.id)
        cnn=np.vstack([z['oof'],z['test']]);assert np.allclose(cnn.sum(1),1,atol=1e-4)
    x,_=features(pd.concat([tr,te]))
    orig=np.column_stack([x[:,:6],load('k_q8e1'),x[:,6:36],x[:,42:48]])
    # Train across replicates. The CNN is an additional source, independent of pretrained weights.
    copies=[orig,np.column_stack([x[:,:6],load('k_q8e1'),x[:,6:30],load('k_q4bk'),x[:,42:48]])]
    lexical=np.log(np.maximum(cnn,1e-6));lexical-=lexical.mean(1,keepdims=True)
    def pred(a,b):
        base=LogisticRegression(C=.01,max_iter=3000).fit(orig[a],y[a]).predict_proba(orig[b])
        out=[base]
        for w in (0,.4):
            views=copies if not w else [np.column_stack([raw,w*lexical]) for raw in copies]
            m=LogisticRegression(C=.005,max_iter=3000).fit(np.concatenate([raw[a] for raw in views]),np.tile(y[a],2))
            out.append(np.mean([m.predict_proba(raw[b]) for raw in views],axis=0))
        return out
    folds={str(k):list(StratifiedKFold(5,shuffle=True,random_state=k).split(tr,y)) for k in (0,7369,3319,5381)}
    folds['rubrics']=list(StratifiedGroupKFold(5,shuffle=True,random_state=93).split(tr,y,tr.rubrics.fillna('')))
    rows={}
    for key,splits in folds.items():
        hits=np.zeros(3)
        for a,b in splits:
            for i,p in enumerate(pred(a,b)):hits[i]+=(p.argmax(1)==y[b]).sum()
        rows[key]=(hits/n).tolist();print(key,rows[key],flush=True)
    arr=np.array(list(rows.values()));d=arr[:,2]-arr[:,0]
    accepted=bool(d.mean()>=.001 and np.median(d)>.0005 and d[-1]>=0 and (arr[:,2]-arr[:,1]).mean()>0)
    if accepted:
        out=pred(np.arange(n),np.arange(n,len(x)))
        assert np.array_equal(out[0].argmax(1),pd.read_csv(CACHE.parent/'submission.csv').set_index('id').loc[te.id].topic)
        save(10,'cnn_blend',s,te,out[2].argmax(1))
    (OUT/'cnn_integration_cv.json').write_text(json.dumps(dict(cv=rows,accepted=accepted),indent=2))

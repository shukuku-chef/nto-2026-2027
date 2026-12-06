"""Match the target cultivar and storage-age distribution during model comparison."""
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from apple_factors import matrices
from solve import inputs,OUT,save

if __name__=="__main__":
    tr,te,s=inputs(2);y=tr.spoiled.to_numpy()
    frame=pd.concat([tr.drop(columns="spoiled"),te],ignore_index=True)
    cells=frame.variety.astype(str)+"_"+(frame.storage_days//10).astype(str)
    cold=(tr.temperature.to_numpy()<=6)&(tr.storage_days.to_numpy()>=10)
    source=cells.iloc[:len(tr)][cold].value_counts(normalize=True)
    target=cells.iloc[len(tr):].value_counts(normalize=True)
    weights=cells.iloc[:len(tr)].map(target/source).fillna(0).to_numpy()
    variety=pd.get_dummies(frame.variety,dtype=float).to_numpy()
    rows={};tests=[]
    for seed in (0,4201,10957,9521):
        oof=np.empty((len(y),4))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y):
            x,z,_=matrices(frame,a)
            # Cultivar effects may vary with ripeness, age, and lesion count.
            idx=[0,3,4,5,6,-2]
            interaction=(variety[:,:,None]*x[:,None,idx]).reshape(len(x),-1)
            preds=[]
            for w,weighted in [(0,False),(0,True),(.05,True),(.15,True)]:
                train=np.column_stack([x,w*interaction]);neutral=np.column_stack([z,w*interaction])
                importance=weights[a].clip(.15,3)**.5 if weighted else None
                m=LogisticRegression(C=1,max_iter=1000).fit(train[a],y[a],sample_weight=importance)
                preds.append(m.decision_function(neutral))
            pred=np.column_stack(preds);oof[b]=pred[b];tests.append(expit(pred[len(y):]))
        rows[seed]=[[roc_auc_score(y[cold],p[cold],sample_weight=weights[cold]),roc_auc_score(y[cold],p[cold])] for p in oof.T]
    arr=np.array(list(rows.values()));k=int(np.argmax(arr[0,:,0]))
    accept=bool(k and np.all(arr[1:,k,0]>arr[1:,0,0]) and (arr[1:,k,0]-arr[1:,0,0]).mean()>.0001)
    if accept:save(2,'transport',s,te,np.mean(tests,axis=0)[:,k])
    result=dict(cv=rows,winner=k,accepted=accept)
    (OUT/'transport_cv.json').write_text(json.dumps(result,indent=2));print(result)

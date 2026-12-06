"""Partially pool calibration across checkpoint folds, then aggregate the calibrated folds."""
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold,KFold
from reviews_stack import inputs,save,features,load,OUT,CACHE
from review_late import fold_logs


def augmented(old,fold):
    core=old.reshape(len(old),-1,6).mean(1)
    side=np.column_stack([core,np.ones(len(core))])
    group=np.eye(5)[fold]-.2
    return np.column_stack([old,.35*(side[:,:,None]*group[:,None,:]).reshape(len(group),-1)])

if __name__=='__main__':
    tr,te,s=inputs(10);n=len(tr);y=tr.topic.to_numpy();x,_=features(pd.concat([tr,te]))
    old=np.column_stack([x[:,:6],load('k_q8e1'),x[:,6:36],x[:,42:48]])
    groups=np.zeros(n,int)
    for k,(_,b) in enumerate(StratifiedKFold(5,shuffle=True,random_state=0).split(tr,y)):groups[b]=k
    full=augmented(old[:n],groups)
    cv={str(k):list(StratifiedKFold(5,shuffle=True,random_state=k).split(tr,y)) for k in [1231,6863,5503]}
    cv['id_blocks']=list(KFold(5).split(tr))
    cv['rubrics']=list(StratifiedGroupKFold(5,shuffle=True,random_state=93).split(tr,y,tr.rubrics.fillna('')))
    rows={}
    for name,sp in cv.items():
        hit=np.zeros(2)
        for a,b in sp:
            for j,z in enumerate([old,full]):
                m=LogisticRegression(C=.01,max_iter=3000).fit(z[a],y[a])
                hit[j]+=(m.predict(z[b])==y[b]).sum()
        rows[name]=(hit/n).tolist();print(name,rows[name],flush=True)
    arr=np.array(list(rows.values()));d=arr[:,1]-arr[:,0]
    take=bool(d.mean()>.00075 and d[-1]>=0 and (d>=0).sum()>=4)
    if take:
        specs=[('kout_llm','q8e1','k_q8e1'),('kout_ya','ya1','k_ya1'),('kout_tl','tl1','k_tl1'),
               ('kout_ya2','ya2','k_ya2'),('kout_tl2','tl2','k_tl2'),('kout_local','q4b1','l_q4b1')]
        fold_predictions=[fold_logs(*spec) for spec in specs]
        m=LogisticRegression(C=.01,max_iter=3000).fit(full,y)
        pred=[]
        for k in range(5):
            exact=np.column_stack([x[n:,:6]]+[p[k] for p in fold_predictions]+[x[n:,42:48]])
            pred.append(m.predict_proba(augmented(exact,np.full(len(te),k))))
        p0=LogisticRegression(C=.01,max_iter=3000).fit(old[:n],y).predict_proba(old[n:])
        assert np.array_equal(p0.argmax(1),pd.read_csv(CACHE.parent/'submission.csv').set_index('id').loc[te.id].topic)
        save(10,'fold_cal',s,te,(.5*p0+.5*np.mean(pred,axis=0)).argmax(1))
    (OUT/'fold_cal_cv.json').write_text(json.dumps(dict(cv=rows,accepted=take),indent=2))

"""Distinguish complementary teacher judgments from extra small-model checkpoints."""
import json
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from reviews_stack import inputs,save,CACHE,OUT,load,features

if __name__=="__main__":
    tr,te,s=inputs(10);y=tr.topic.to_numpy()
    x,_=features(pd.concat([tr,te]))
    old=np.column_stack([x[:,:6],load('k_q8e1'),x[:,6:36],x[:,42:48]])
    teachers=[log_softmax(np.load(CACHE/f'kout_zs3/zs_qwen3_32b_{k}.npy'),axis=1) for k in ['a','b']]
    extra=np.mean(teachers,axis=0)
    # Fit on log-probabilities to retain the confidence scale of the incumbent.
    configs=[old,np.column_stack([old,.5*extra]),np.column_stack([old,.5*extra,.5*load('k_q4bc')])]
    rows={}
    for seed in [0,2333,7901,8597,13007]:
        hits=np.zeros(len(configs))
        for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y):
            for i,z in enumerate(configs):
                m=LogisticRegression(C=.01,max_iter=3000).fit(z[a],y[a])
                hits[i]+=(m.predict(z[b])==y[b]).sum()
        rows[seed]=(hits/len(y)).tolist()
    k=int(np.argmax(rows[0]));d=np.array(list(rows.values()))[1:,k]-np.array(list(rows.values()))[1:,0]
    take=bool(k and d.mean()>=.001 and (d>=0).all())
    if take:
        z=configs[k];m=LogisticRegression(C=.01,max_iter=3000).fit(z[:len(y)],y)
        save(10,'teacher',s,te,m.predict(z[len(y):]))
    result=dict(cv=rows,winner=k,accepted=take)
    (OUT/'teacher_cv.json').write_text(json.dumps(result,indent=2));print(result)

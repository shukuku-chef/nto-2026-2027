"""Pair the reproduced November champion with the newer regularized stack."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from reviews_stack import inputs, save, OUT, CACHE, load, features, model

if __name__ == "__main__":
    tr,te,sample=inputs(10)
    y=tr.topic.to_numpy()
    current,_=features(pd.concat([tr,te]))
    old=np.column_stack([current[:,:6],load("k_q8e1"),current[:,6:36],current[:,42:48]])
    def predictions(a,b):
        former=LogisticRegression(C=.01,max_iter=3000).fit(old[a],y[a]).predict_proba(old[b])
        recent=model(.003).fit(current[a],y[a]).predict_proba(current[b])
        return former, (former+recent)/2, recent
    seeds=(0,8693,5431,7237,3643)
    rows={}
    for seed in seeds:
        counts=np.zeros(3)
        for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y):
            for i,p in enumerate(predictions(a,b)):
                counts[i]+=(p.argmax(1)==y[b]).sum()
        rows[seed]=(counts/len(y)).tolist()
    prev,blend,new=predictions(np.arange(len(tr)),np.arange(len(tr),len(current)))
    old_csv=pd.read_csv(CACHE.parent/"submission.csv").set_index("id")
    assert np.array_equal(prev.argmax(1),old_csv.loc[te.id].topic)
    assert np.array_equal(new.argmax(1),pd.read_csv(OUT/"task10_ad_stack.csv").set_index("id").loc[te.id].topic)
    accept=all(r[1]>r[0] for r in rows.values())
    if accept:save(10,"paired",sample,te,blend.argmax(1))
    result=dict(cv=rows,accepted=accept,changed_vs_champion=int(np.sum(prev.argmax(1)!=blend.argmax(1))))
    (OUT/"paired_cv.json").write_text(json.dumps(result,indent=2))
    print(result)

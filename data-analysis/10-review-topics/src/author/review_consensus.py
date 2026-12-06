"""Reliability of expert agreement, preserving extra families from the existing AD cache."""
import json
import numpy as np
import pandas as pd
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from reviews_stack import inputs, features, CACHE, OUT, load, save

if __name__ == "__main__":
    tr,te,sample=inputs(10)
    y=tr.topic.to_numpy()
    x,_=features(pd.concat([tr,te]))
    prompts=np.stack([log_softmax(np.load(CACHE/f"kout_zs3/zs_qwen3_32b_{k}.npy"),axis=1) for k in ("a","b")])
    p32=prompts.mean(axis=0)
    enc=np.stack([load(k) for k in ("k_userbge","k_xlmrl","k_rosberta","k_bgem3ft","l_userbge_s2","l_userbge")])
    diverse=np.column_stack([p32,np.exp(p32),enc.std(axis=0),load("bgem3"),load("tfidf"),load("k_q4bc")])
    def evaluate(a,b):
        base=StandardScaler().fit(x[a]).transform(x)
        z=StandardScaler().fit(diverse[a]).transform(diverse)
        probs=[]
        for weight in (0,.15,.40):
            features_=np.column_stack([base,weight*z])
            m=LogisticRegression(C=.003,max_iter=1500).fit(features_[a],y[a])
            probs.append(m.predict_proba(features_[b]))
        return probs
    results={}
    for seed in [0,8191,7879,6011,13397]:
        hits=np.zeros(3)
        for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y):
            for i,p in enumerate(evaluate(a,b)):
                hits[i]+=(p.argmax(1)==y[b]).sum()
        results[seed]=(hits/len(y)).tolist()
    winner=np.argmax(results[0]).item()
    gains=np.array(list(results.values()))[:,winner]-np.array(list(results.values()))[:,0]
    accepted=bool(winner and gains[1:].mean()>.0005 and (gains[1:]>=0).sum()>=3)
    if accepted:
        p=evaluate(np.arange(len(tr)),np.arange(len(tr),len(x)))[winner]
        save(10,"consensus",sample,te,p.argmax(1))
    result=dict(cv=results,winner=winner,accepted=accepted)
    (OUT/"consensus_cv.json").write_text(json.dumps(result,indent=2))
    print(result)

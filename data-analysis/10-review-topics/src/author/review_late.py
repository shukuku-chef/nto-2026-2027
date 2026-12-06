"""Validate late pooling using independent model runs as stand-ins for test folds."""
import json
from itertools import product
import numpy as np
import pandas as pd
from scipy.special import softmax, logsumexp
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from reviews_stack import inputs, save, CACHE, OUT, load, features


def fold_logs(directory, tag, cache_name):
    stack = []
    for i in range(5):
        a = np.load(CACHE / directory / f"{tag}_f{i}_test.npy")
        if not np.allclose(a.sum(1),1,atol=.001) or (a<0).any():
            a = softmax(a,axis=1)
        stack.append(np.log(np.maximum(a,1e-6)))
    assert np.allclose(np.exp(load(cache_name)[4000:]),np.exp(stack).mean(0),atol=2e-6)
    return stack


def pooled(logs):
    return logsumexp(logs,axis=0)-np.log(len(logs))


if __name__ == "__main__":
    tr, te, sample = inputs(10)
    y=tr.topic.to_numpy()
    all_x,_=features(pd.concat([tr,te]))
    names=[("k_ya1","k_ya2"),("k_tl1","k_tl2"),("l_q4b1","k_q4bk")]
    families=[[load(n)[:len(tr)] for n in pair] for pair in names]
    enc=all_x[:,:6]; prompt=all_x[:,42:48]; q8=load("k_q8e1")
    def design(index,parts):
        return np.column_stack([enc[index],q8[index],*parts,prompt[index]])
    choices=list(product((0,1),repeat=3))
    experts=[design(slice(0,len(tr)),[g[j] for g,j in zip(families,choice)]) for choice in choices]
    early=design(slice(0,len(tr)),[pooled(group) for group in families])
    old=np.column_stack([enc,q8,all_x[:,6:36],prompt])
    def fit(a):
        x=np.concatenate([e[a] for e in experts])
        return LogisticRegression(C=.01/len(experts),max_iter=2000).fit(x,np.tile(y[a],len(experts)))
    rows={}
    for seed in (0,1009,9173):
        correct=np.zeros(3)
        for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y):
            m=fit(a)
            late=np.mean([m.predict_proba(e[b]) for e in experts],axis=0)
            base=LogisticRegression(C=.01,max_iter=2000).fit(old[a],y[a]).predict(old[b])
            correct+= [(base==y[b]).sum(),(m.predict(early[b])==y[b]).sum(),(late.argmax(1)==y[b]).sum()]
        rows[seed]=(correct/len(tr)).tolist()
    good=all(v[2]>v[0] for v in rows.values()) and np.mean([v[2]-v[1] for v in rows.values()])>=0
    if good:
        manifest=[("kout_ya","ya1","k_ya1"),("kout_ya2","ya2","k_ya2"),
                  ("kout_tl","tl1","k_tl1"),("kout_tl2","tl2","k_tl2"),
                  ("kout_local","q4b1","l_q4b1"),("kout_q4b_base","q4bk1","k_q4bk")]
        folds=[fold_logs(*spec) for spec in manifest]
        m=fit(np.arange(len(tr))); preds=[]
        for i in range(5):
            for choice in choices:
                x=design(slice(len(tr),None),[folds[2*k+j][i] for k,j in enumerate(choice)])
                preds.append(m.predict_proba(x))
        save(10,"late",sample,te,np.mean(preds,axis=0).argmax(1))
    (OUT/"late_cv.json").write_text(json.dumps(dict(cv=rows,accepted=bool(good)),indent=2))
    print(rows,good)

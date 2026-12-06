"""Fit review-neighbourhood corrections on a GPU. NumPy fallback has identical equations."""
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from reviews_stack import inputs,save,features,load,CACHE,OUT


def kernel_corrections(xp,e,base,y,a):
    p=xp.asarray(base,dtype=xp.float32)
    # Center the representations on each fold's training rows only.
    norm=e-e[a].mean(axis=0)
    norm=norm/xp.maximum(xp.linalg.norm(norm,axis=1,keepdims=True),1e-8)
    semantic=xp.clip(norm@norm[a].T,-1,1)
    affinity=xp.sqrt(p)@xp.sqrt(p[a]).T
    # Similar words can require opposite corrections for different competing topics.
    joint=affinity**4 * (.4*semantic+.6*semantic**3)
    residual=xp.eye(6,dtype=xp.float32)[xp.asarray(y[a])]-p[a]
    predictions=[p]
    for ridge in [3.,15.]:
        matrix=joint[a].copy()
        matrix.flat[::len(a)+1]+=ridge
        coef=xp.linalg.solve(matrix,residual)
        pred=xp.maximum(p+.6*(joint@coef),1e-7)
        predictions.append(pred/pred.sum(1,keepdims=True))
    return [xp.asnumpy(v) if hasattr(xp,'asnumpy') else v for v in predictions]


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--cpu',action='store_true');args=parser.parse_args()
    if args.cpu:
        xp=np
    else:
        import cupy as xp
        print(xp.cuda.runtime.getDeviceProperties(0)['name'],flush=True)
    tr,te,s=inputs(10);y=tr.topic.to_numpy()
    x,_=features(pd.concat([tr,te]))
    old=np.column_stack([x[:,:6],load('k_q8e1'),x[:,6:36],x[:,42:48]])
    emb=xp.asarray(np.load(CACHE/'emb_bgem3.npy'),dtype=xp.float32)
    def predict(a):
        p=LogisticRegression(C=.01,max_iter=3000).fit(old[a],y[a]).predict_proba(old)
        return kernel_corrections(xp,emb,p,y,a)
    rows={}
    for seed in [0,8353,9109,5471]:
        hits=np.zeros(3)
        for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y):
            for i,p in enumerate(predict(a)):hits[i]+=(p[b].argmax(1)==y[b]).sum()
        rows[seed]=(hits/len(y)).tolist()
        print(seed,rows[seed],flush=True)
    k=int(np.argmax(rows[0]))
    take=bool(k and all(r[k]>r[0] for r in rows.values()))
    if take:save(10,'kernel_joint',s,te,predict(np.arange(len(y)))[k][len(y):].argmax(1))
    (OUT/'joint_cv.json').write_text(json.dumps(dict(cv=rows,winner=k,accepted=take),indent=2))

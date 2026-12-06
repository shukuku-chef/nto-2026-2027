"""Learn lexical corrections for the opening, conclusion and contrast in a review."""
import json
import re
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.special import logsumexp, softmax
from scipy.optimize import minimize
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from reviews_stack import inputs, save, OUT, features, load

def passages(text):
    parts=[p.strip() for p in re.split(r'[.!?\n]+',text) if p.strip()] or [text]
    tail=re.split(r'\b(?:но|однако|зато|хотя|единственный минус)\b',text,flags=re.I)
    return [text,parts[0],parts[-1],tail[-1] if len(tail)>1 else '']

def corrections(x,base,y,a,penalty):
    offs=np.log(np.maximum(base,1e-9));u=x[a];onehot=np.eye(6)[y[a]]
    # Only active columns affect this fold's loss.
    used=u.getnnz(axis=0)>0
    u=u[:,used];mask=np.flatnonzero(used)
    def fun(w):
        mat=w.reshape(-1,6);h=offs[a]+u@mat
        loss=(logsumexp(h,axis=1)-h[np.arange(len(a)),y[a]]).sum()+penalty*(w@w)/2
        grad=u.T@(softmax(h,axis=1)-onehot)+penalty*mat
        return loss,grad.ravel()
    res=minimize(fun,np.zeros(len(mask)*6),method='L-BFGS-B',jac=True,options={'maxiter':80})
    assert res.success
    return softmax(offs+x[:,used]@res.x.reshape(-1,6),axis=1)

if __name__=="__main__":
    tr,te,sample=inputs(10);frame=pd.concat([tr,te]);y=tr.topic.to_numpy()
    blocks=list(zip(*[passages(t) for t in frame.text]))
    vectors=[]
    for texts in blocks:
        for analyzer,span in [('word',(1,2)),('char_wb',(3,4))]:
            vec=HashingVectorizer(n_features=8192,analyzer=analyzer,ngram_range=span)
            vectors.append(vec.transform(texts))
    x=normalize(hstack(vectors,format='csr'))
    std,_=features(frame)
    old=np.column_stack([std[:,:6],load('k_q8e1'),std[:,6:36],std[:,42:48]])
    def pred(a):
        p=LogisticRegression(C=.01,max_iter=3000).fit(old[a],y[a]).predict_proba(old)
        return [p]+[corrections(x,p,y,a,k) for k in (1.,4.)]
    rows={}
    for seed in (0,2333,7901,8597):
        hits=np.zeros(3)
        for a,b in StratifiedKFold(5,shuffle=True,random_state=seed).split(tr,y):
            for i,p in enumerate(pred(a)):hits[i]+=(p[b].argmax(1)==y[b]).sum()
        rows[seed]=(hits/len(y)).tolist()
        print(seed,rows[seed],flush=True)
    chosen=int(np.argmax(rows[0]))
    take=bool(chosen and all(r[chosen]>r[0] for r in rows.values()))
    if take:save(10,'passages',sample,te,pred(np.arange(len(y)))[chosen][len(y):].argmax(1))
    (OUT/'passages_cv.json').write_text(json.dumps(dict(cv=rows,winner=chosen,accepted=take),indent=2))

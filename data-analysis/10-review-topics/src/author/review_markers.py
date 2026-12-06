"""Cross-fit topic markers and use their within-review order statistics as evidence."""
import json,re,zlib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from reviews_stack import inputs,save,features,load,OUT,CACHE

def tokenize(text):
    words=[w[:5] for w in re.findall(r'[а-яёa-z]{3,}',text.lower().replace(r'\n',' '))]
    tokens=words+[a+' '+b for a,b in zip(words,words[1:])]
    return np.unique([zlib.crc32(w.encode())%65536 for w in tokens] or [0])

def fit_markers(docs,labels,ix,indices):
    counts=np.array([docs[ix[labels[ix]==c]].sum(0).A1 for c in range(6)])
    classes=np.bincount(labels[ix],minlength=6)[:,None]
    totals=counts.sum(0)
    prior=(totals+.1)/(len(ix)+1)
    odds=(counts+8*prior)/(classes+8)
    rest=(totals-counts+8*prior)/(len(ix)-classes+8)
    scores=(np.log(odds/rest)*totals/(totals+8)).T
    results=[]
    for i in indices:
        tokens=docs.indices[docs.indptr[i]:docs.indptr[i+1]]
        ordered=np.sort(scores[tokens],axis=0)
        results.append(np.concatenate([ordered[-1],ordered[-4:].mean(0),ordered[-10:].mean(0),ordered.mean(0),ordered[:3].mean(0)]))
    return np.array(results)


if __name__=='__main__':
    tr,te,s=inputs(10);n=len(tr);y=tr.topic.to_numpy();df=pd.concat([tr,te])
    ids=[tokenize(t) for t in df.text]
    indptr=np.r_[0,np.cumsum([len(v) for v in ids])]
    docs=csr_matrix((np.ones(indptr[-1],np.float32),np.concatenate(ids),indptr),shape=(len(df),65536))
    x,_=features(df);old=np.column_stack([x[:,:6],load('k_q8e1'),x[:,6:36],x[:,42:48]])
    def pred(a,b):
        cross=np.zeros((len(a),30))
        for inner,val in StratifiedKFold(4,shuffle=True,random_state=31).split(a,y[a]):
            cross[val]=fit_markers(docs,y,a[inner],a[val])
        sc=StandardScaler().fit(cross)
        test=sc.transform(fit_markers(docs,y,a,b))
        out=[]
        for w in [0,.5,1.5]:
            train=old[a] if w==0 else np.column_stack([old[a],w*sc.transform(cross)])
            valid=old[b] if w==0 else np.column_stack([old[b],w*test])
            m=LogisticRegression(C=.01,max_iter=3000).fit(train,y[a])
            out.append(m.predict_proba(valid))
        return out
    folds={str(k):list(StratifiedKFold(5,shuffle=True,random_state=k).split(tr,y)) for k in (0,3373,7441)}
    folds['rubrics']=list(StratifiedGroupKFold(5,shuffle=True,random_state=93).split(tr,y,tr.rubrics.fillna('')))
    rows={}
    for key,splits in folds.items():
        hits=np.zeros(3)
        for a,b in splits:
            for i,p in enumerate(pred(a,b)):hits[i]+=(p.argmax(1)==y[b]).sum()
        rows[key]=(hits/n).tolist();print(key,rows[key],flush=True)
    arr=np.array(list(rows.values()));k=int(np.argmax(arr[0]));d=arr[1:,k]-arr[1:,0]
    take=bool(k and d.mean()>.001 and d[-1]>=0 and np.median(d)>0)
    if take:
        ps=pred(np.arange(n),np.arange(n,len(x)))
        assert np.array_equal(ps[0].argmax(1),pd.read_csv(CACHE.parent/'submission.csv').set_index('id').loc[te.id].topic)
        save(10,'markers',s,te,ps[k].argmax(1))
    (OUT/'markers_cv.json').write_text(json.dumps(dict(cv=rows,winner=k,accepted=take),indent=2))

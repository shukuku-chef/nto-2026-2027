import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='2'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer,TfidfTransformer
from sklearn.preprocessing import normalize
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB

root=Path(__file__).resolve().parents[3]
data=root/'data/6'
unl,lab,test=[pd.read_csv(data/f'{n}.csv') for n in ('unlabeled','labeled','test')]
v=CountVectorizer(dtype=np.float64)
u=v.fit_transform(unl['items'])
l,t=[v.transform(d['items']) for d in (lab,test)]
idf=TfidfTransformer().fit_transform(u)
z=normalize(TruncatedSVD(n_components=10,random_state=42).fit_transform(idf))
assign=KMeans(10,n_init=5,random_state=42).fit_predict(z)
resp=np.eye(10)[assign]
background=(np.asarray(u.sum(0)).ravel()+1)/(u.sum()+u.shape[1])
for i in range(65):
    counts=u.T@resp+100*background[:,None]
    theta=np.log(counts/counts.sum(0))
    prior=np.log(resp.mean(0)+1e-9)
    posterior=softmax(u@theta+prior,axis=1)
    delta=np.abs(posterior-resp).mean()
    resp=posterior
    if delta<1e-6:
        break
y=lab.customer_type.to_numpy()
def decode(train,x):
    loglike=l[train]@theta+prior
    scores=loglike.T@np.eye(10)[y[train]]
    src,dest=linear_sum_assignment(-scores)
    mapping=np.empty(10,int)
    mapping[src]=dest
    return mapping[np.argmax(x@theta+prior,axis=1)]
scores={'baseline':[],'mixture':[]}
for tr,va in StratifiedKFold(5,shuffle=True,random_state=42).split(y,y):
    base=MultinomialNB().fit(l[tr],y[tr]).predict(l[va])
    for name,p in [('baseline',base),('mixture',decode(tr,l[va]))]:
        scores[name].append(float(np.mean(y[va]==p)))
p=decode(np.arange(len(y)),t)
sub=pd.read_csv(data/'sample_submission.csv')
assert sub.receipt_id.equals(test.receipt_id)
sub['customer_type']=p
out=root/'outbox/B_6_v1'
sub.to_csv(out.with_suffix('.csv'),index=False)
info=dict(task=6,metric='accuracy',fold_scores=scores,cv={k:np.mean(v) for k,v in scores.items()},rows=len(sub),method='multinomial mixture EM and Hungarian matching',iterations=i+1)
out.with_suffix('.json').write_text(json.dumps(info,indent=2))
print(info)

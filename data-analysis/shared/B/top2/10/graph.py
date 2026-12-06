"""Inductive document graph over official reviews, with training-only neighbor labels."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='2'
from pathlib import Path
import json,re,sys
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold,StratifiedKFold
from sklearn.preprocessing import normalize
from scipy.stats import binomtest
here=Path(__file__).resolve().parent
root=here.parents[3]
cache=root/'work/C/local_max'
def normalize_text(d):
    return d.text.fillna('').str.lower().str.replace('ё','е')
def stems(d):
    return d.map(lambda s:' '.join(w[:5] for w in re.findall(r'[а-яa-z0-9]+',s)))
def train_vectors(a):
    s=normalize_text(a)
    w=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True,dtype=np.float32)
    c=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,4),min_df=4,sublinear_tf=True,max_features=21000,dtype=np.float32)
    x=w.fit_transform(stems(s));v=c.fit_transform(s)
    svd=TruncatedSVD(n_components=80,n_iter=5,random_state=1973)
    z=svd.fit_transform(x)
    return (w,c,svd),x,v,normalize(z/np.sqrt(svd.singular_values_))
def vectorize(b,state):
    s=normalize_text(b);w,c,svd=state
    x=w.transform(stems(s));v=c.transform(s)
    return x,v,normalize(svd.transform(x)/np.sqrt(svd.singular_values_))
def neighbor_weights(sim,m=28,exclude_self=False):
    if exclude_self:np.fill_diagonal(sim,-np.inf)
    idx=np.argpartition(sim,-m,axis=1)[:,-m:]
    val=np.take_along_axis(sim,idx,axis=1).clip(.002,None)**4
    val/=val.sum(1,keepdims=True)
    offsets=np.arange(0,(len(idx)+1)*m,m)
    return sparse.csr_matrix((val.ravel(),idx.ravel(),offsets),shape=sim.shape)
def similar(x,v,z,train_x,train_v,train_z,weights):
    # The label-informed word contrast is refitted on each training fold only.
    word=(normalize(x.multiply(weights))@normalize(train_x.multiply(weights)).T).toarray()
    return .44*word+.18*(v@train_v.T).toarray()+.38*(z@train_z.T)
def fit(a):
    state,x,v,z=train_vectors(a);y=a.topic.to_numpy()
    counts=np.stack([np.asarray(x[y==k].sign().sum(0)).ravel() for k in range(6)])
    size=np.bincount(y)
    rel=(counts+1)/(size[:,None]+2)
    weight=(.55+np.log(rel.max(0)/rel.min(0)).clip(0,4)*counts.sum(0)/(counts.sum(0)+18)).astype('float32')
    W=neighbor_weights(similar(x,v,z,x,v,z,weight),exclude_self=True)
    labels=np.eye(6)[y]
    diffusion=labels.copy()
    for _ in range(8):diffusion=.65*labels+.35*(W@diffusion)
    return dict(state=state,x=x,v=v,z=z,weights=weight,diffusion=diffusion,labels=labels,prior=labels.mean(0))
def predict(s,b):
    x,v,z=vectorize(b,s['state'])
    p=[]
    for i in range(0,len(b),256):
        sl=slice(i,i+256)
        W=neighbor_weights(similar(x[sl],v[sl],z[sl],s['x'],s['v'],s['z'],s['weights']))
        posterior=W@s['diffusion']
        p.append(np.log(.03*s['prior']+.97*posterior))
    return np.vstack(p)
def folds(a):
    norm=a.text.fillna('').str.lower().str.replace(r'\W+','',regex=True);idx=np.argsort(a.id.to_numpy())
    return {'group':StratifiedGroupKFold(4,shuffle=True,random_state=27).split(a,a.topic,norm),
            'history':StratifiedKFold(5,shuffle=True,random_state=31415).split(a,a.topic),'id_holdout':[(idx[:3200],idx[3200:])]}
def cached(tag,i,b):
    p=np.load(cache/f'10_{tag}_{i}.npz');q=np.load(cache/f'pair_{tag}_{i}.npz')
    assert np.array_equal(b.id,p['id']) and np.array_equal(b.id,q['id'])
    return .65*p['old']+.35*q['pair']
def compare(a,fit_model,score_fn,name):
    report={}
    for tag,split in folds(a).items():
        rows=[]
        for i,(tr,va) in enumerate(split):
            aa,bb=a.iloc[tr],a.iloc[va];y=bb.topic.to_numpy()
            base=cached(tag,i,bb);other=score_fn(fit_model(aa),bb)
            old=base.argmax(1)==y
            row={}
            for w in [0,.10,.25,.50,1]:
                new=((1-w)*base+w*other).argmax(1)==y
                row[str(w)]=dict(correct=int(new.sum()),n=len(y),wins=int((new&~old).sum()),losses=int((~new&old).sum()))
            rows.append(row)
        report[tag]=rows
        print(tag,{w:sum(r[w]['correct'] for r in rows)/sum(r[w]['n'] for r in rows) for w in rows[0]},flush=True)
    (here/f'{name}.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':compare(pd.read_csv(root/'data/10/train.csv'),fit,predict,'graph')

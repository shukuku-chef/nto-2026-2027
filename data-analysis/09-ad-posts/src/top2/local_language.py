"""Hierarchical channel language model using training-only occurrence counts."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from ad9 import old,numeric,rank,D
from channel_style import matrices
from style_run import splits
from stress import stress_splits,thin

def statistics(mats,train):
    channels,idx=np.unique(train.channel.to_numpy(),return_inverse=True)
    cats,ic=np.unique(train.channel_category.to_numpy(),return_inverse=True)
    n=len(train);yc=train.is_ad.to_numpy(dtype=int)
    scopes=[np.zeros(n,int),ic,idx]
    sizes=[];sums=[]
    for ids in scopes:
        labs=2*ids+yc
        indicator=csr_matrix((np.ones(n,np.float32),(labs,np.arange(n))),shape=(2*(ids.max()+1),n))
        sizes.append(np.bincount(labs,minlength=indicator.shape[0]))
        sums.append([(indicator@mat.sign()).tocsr() for mat in mats])
    return dict(ch={c:i for i,c in enumerate(channels)},cat={c:i for i,c in enumerate(cats)},sizes=sizes,sums=sums)

def summaries(model,mats,q):
    out=[]
    for j,m in enumerate(mats):
        count=model['sums'][0][j].toarray()
        prior=(count+.5)/(model['sizes'][0][:,None]+1)
        features=np.zeros((len(q),30),dtype=np.float32)
        for channel,rows in q.reset_index(drop=True).groupby('channel').indices.items():
            ci=model['ch'].get(channel,-1);ct=model['cat'].get(q.channel_category.iloc[rows[0]],-1)
            freq=prior
            mgroup=m[rows].tocsr(); known=np.zeros_like(freq[0])
            for scope,index in enumerate([0,ct,ci]):
                if scope and index>=0:
                    cnt=model['sums'][scope][j][2*index:2*index+2].toarray()
                    sz=model['sizes'][scope][2*index:2*index+2]
                    strength=22 if scope==1 else 12
                    freq=(cnt+strength*freq)/(sz[:,None]+strength)
                    known=cnt.sum(0)
                lr=np.log(freq[1]/freq[0]).clip(-4,4)
                for ii,r in enumerate(rows):
                    st,en=mgroup.indptr[ii:ii+2]
                    keys=mgroup.indices[st:en]; w=mgroup.data[st:en]
                    if not len(keys):continue
                    a=lr[keys]; count=np.minimum(5,len(a)); ordered=np.partition(a,(count-1,len(a)-count))
                    seen=(known[keys]>0)
                    features[r,10*scope:10*scope+10]=[
                        a.mean(),np.average(a,weights=w),np.abs(a).mean(),a.max(),a.min(),
                        ordered[-count:].mean(),ordered[:count].mean(),seen.mean(),
                        a[seen].mean() if seen.any() else 0.,np.mean((a>.7))-np.mean((a<-.7))]
        out.append(features)
    return np.column_stack(out)
def build(mats,z,a):
    gy=old.norm(a);y=a.is_ad.to_numpy();parts=[];ys=[]
    for tr,va in StratifiedGroupKFold(3,shuffle=True,random_state=295).split(a,y,gy):
        model=statistics([m[tr] for m in mats],a.iloc[tr])
        f=summaries(model,[m[va] for m in mats],a.iloc[va])
        parts.append(np.column_stack([f,z[va]]));ys.extend(y[va])
        del model
    tree=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=12,l2_regularization=7,min_samples_leaf=22,
                                        random_state=295).fit(np.vstack(parts),ys)
    return statistics(mats,a),tree
def predict(model,mats,z,q):
    ref,tree=model
    return rank(tree.decision_function(np.column_stack([summaries(ref,mats,q),z])))
def main():
    a=pd.read_csv(old.ROOT/'data/9/train.csv');raw=matrices(a);z=numeric(a)
    folds=splits(a)
    for k,f in stress_splits(a).items():folds[k]=[f]
    for k,fs in folds.items():
        for i,(tr,va) in enumerate(fs):
            dest=D/f'language_{k}_{i}.npz'
            if dest.exists():continue
            t=a.iloc[tr] if k!='thinned' else thin(a.iloc[tr]);q=a.iloc[va]
            model=build([m[tr] for m in raw],z[tr],t)
            pred=predict(model,[m[va] for m in raw],z[va],q)
            from sklearn.metrics import roc_auc_score
            np.savez_compressed(dest,id=q.id,pred=pred)
            print(k,i,roc_auc_score(q.is_ad,pred),flush=True);del model
if __name__=='__main__':main()

"""Hierarchical comparable-apartment kernel with inner unit validation."""
import os
for variable in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[variable]='1'
import sys
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from sklearn.model_selection import KFold
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[2]/'A/4'))
from cold_start import train,test,fit,coverage,identity,apply,design

def kernel(left,right):
    def features(d):
        return np.c_[np.log(d.area_m2/50)/.35,d.rooms/1.3,d.metro_min/13,
                     (d.year_built-1990)/23,d.floor/d.floors_total,d.floors_total/12]
    local=np.exp(-.5*cdist(features(left),features(right),'sqeuclidean'))
    def equal(key):
        return left[key].to_numpy()[:,None]==right[key].to_numpy()
    district,quality,rooms=map(equal,['district','renovation','rooms'])
    return local*(.4+.8*district+.8*quality+.5*(district&quality))+.3*(rooms&quality)+.3*(district&quality)

def predict(tr,va):
    base=fit(tr,'ridge=25')
    old=apply(va,base)
    cold=coverage(tr,va)!='repeat'
    flat=tr.drop_duplicates(identity).reset_index(drop=True)
    ids=pd.MultiIndex.from_frame(flat[identity]).to_flat_index()
    y=base['levels'].reindex(ids).to_numpy()
    def mean(d,state):
        return state['model'].predict(design(d,state))+.75*np.log(d.area_m2/50).to_numpy()
    k=kernel(flat,flat)
    # Inner folds refit the entire hedonic mean excluding validation flats.
    options=[2.,12.,60.,np.inf]
    loss=np.zeros(len(options))
    trids=pd.MultiIndex.from_frame(tr[identity]).to_flat_index()
    for a,b in KFold(3,shuffle=True,random_state=419).split(flat):
        inside=tr[trids.isin(ids[a])]
        prior=fit(inside,'ridge=25')
        levels=prior['levels'].reindex(ids[a]).to_numpy()
        obs=tr[trids.isin(ids[b])].copy()
        idx=ids.get_indexer(pd.MultiIndex.from_frame(obs[identity]).to_flat_index())
        resid=levels-mean(flat.iloc[a],prior)
        raw=mean(obs,prior)+prior['bias']+prior['slope']*obs.month.to_numpy()
        for i,reg in enumerate(options):
            adj=0 if np.isinf(reg) else k[np.ix_(idx,a)]@solve(k[np.ix_(a,a)]+np.eye(len(a))*reg,resid,assume_a='pos')
            loss[i]+=np.abs(np.exp(raw+adj)/obs.price-1).sum()
    reg=options[np.argmin(loss)]
    new=old.copy()
    if np.isfinite(reg):
        residual=y-mean(flat,base)
        adj=kernel(va[cold],flat)@solve(k+np.eye(len(k))*reg,residual,assume_a='pos')
        d=va[cold]
        new[cold]=500*np.round(np.exp(mean(d,base)+base['bias']+base['slope']*d.month+adj)/500)
    return old,new,reg

def main():
    records=[]
    weights=pd.Series(coverage(train,test)).value_counts()/len(test)
    for group,windows in dict(main=[(6,6),(9,6),(12,6)],late=[(15,3)],stress=[(4,3),(7,3),(10,3),(13,3),(16,2)]).items():
        for end,h in windows:
            tr=train[train.month<=end];va=train[train.month.between(end+1,end+h)]
            old,new,reg=predict(tr,va)
            z=pd.DataFrame(dict(segment=coverage(tr,va),old=np.abs(old/va.price-1),new=np.abs(new/va.price-1)))
            cold=z.segment!='repeat'
            delta=(z.new-z.old).groupby(z.segment).mean()
            records.append(dict(window=group,end=end,reg=reg,old=z.old.mean(),new=z.new.mean(),cold_old=z.old[cold].mean(),cold_new=z.new[cold].mean(),weighted_delta=delta.reindex(weights.index).dot(weights)))
    res=pd.DataFrame(records)
    res.to_csv(folder/'folds.csv',index=False)
    print(res.to_string(index=False))
    print(weights)
if __name__=='__main__':main()

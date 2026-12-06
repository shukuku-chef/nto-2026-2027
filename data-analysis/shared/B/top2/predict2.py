"""Reproduce the quality mixture from the saved training transforms."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='2'
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.special import digamma
here=Path(__file__).resolve().parent
def run_one(d,s):
    x=pd.get_dummies(d.drop(columns=['id','spoiled'],errors='ignore'),dtype=float)
    gas=np.log(x.pop('ethylene'))-s['slope']*(x.pop('temperature')-4)
    x['log_spots']=np.log1p(x.spots);x['log_gas']=gas;x['warm']=0.
    z=s['scale'].transform(x.reindex(columns=s['columns'],fill_value=0))
    mean=s['poisson'].predict(np.delete(z,[6,-3,-1],axis=1)).clip(.04,100.)
    rate=1+s['shape']/mean;alpha=s['shape']+d.spots.to_numpy()
    counts=np.column_stack([alpha/rate,digamma(alpha)-np.log(rate)])
    z=np.column_stack([z,.5*s['count_scaler'].transform(counts)])
    cov=np.column_stack([np.ones(len(z)),z[:,0],z[:,7:11]])
    w=z[:,[3,4,5,6,-4,-2,-1]]
    res=s['rescaler'].transform(w-s['reg'].predict(cov)).clip(-5,5)
    dev=s['gate'].predict_proba(res)-s['center']
    extra=np.einsum('ij,ik->ijk',dev,np.column_stack([np.ones(len(z)),res])).reshape(len(z),-1)
    return s['expert'].predict_proba(np.column_stack([z,s['strength']*extra]))[:,1]
if __name__=='__main__':
    d=pd.read_csv(sys.argv[1])
    p=np.mean([run_one(d,s) for s in joblib.load(here/'model2.joblib')],axis=0)
    pd.DataFrame({'id':d.id,'spoiled':p}).to_csv(sys.argv[2],index=False)

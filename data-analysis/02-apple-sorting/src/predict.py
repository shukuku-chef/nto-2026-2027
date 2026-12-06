"""Predict with the frozen counts or v2 model, without training data."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='2'
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.special import digamma

def predict(frame,state,version):
    x=pd.get_dummies(frame.drop(columns=['id','spoiled'],errors='ignore'),dtype=float)
    log_gas=np.log(x.pop('ethylene'))-state['slope']*(x.pop('temperature')-4)
    x['log_spots']=np.log1p(x.spots)
    x['log_gas']=log_gas
    x['warm']=0.
    z=state['scale'].transform(x.reindex(columns=state['columns'],fill_value=0))
    mean=state['poisson'].predict(np.delete(z,[6,-3,-1],axis=1)).clip(.04,100.)
    shape=state['shape']
    rate=1+shape/mean
    alpha=shape+frame.spots.to_numpy()
    counts=np.column_stack([alpha/rate,digamma(alpha)-np.log(rate)])
    z=np.column_stack([z,.5*state['count_scaler'].transform(counts)])
    if version=='counts':
        return state['counts_model'].predict_proba(z)[:,1]
    phys=z[:,[0,1,3,4,5,6,-4,-2,-1]]
    sm=state['spline'].transform(phys)
    subset=phys[:,[0,2,3,5,6,7]]
    j,k=np.tril_indices(subset.shape[1],-1)
    pairs=np.clip(subset[:,j]*subset[:,k],-8,8)
    return state['v2_model'].predict_proba(np.column_stack([z,.03*sm,.08*pairs]))[:,1]
if __name__=='__main__':
    if len(sys.argv)!=4 or sys.argv[1] not in ('counts','v2'):
        raise SystemExit('python3 predict.py counts|v2 input.csv output.csv')
    frame=pd.read_csv(sys.argv[2])
    ensemble=joblib.load(Path(__file__).with_name('models.joblib'))
    probs=np.mean([predict(frame,m,sys.argv[1]) for m in ensemble],axis=0)
    pd.DataFrame({'id':frame.id,'spoiled':probs}).to_csv(sys.argv[3],index=False)

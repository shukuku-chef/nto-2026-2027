"""Predict using the serialized six-profile mixture plus the frozen incumbent."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit,logsumexp,softmax,logit
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'C/5'))
from mixture import features

def joint(m,h,loc,cov,prob,prior):
    s=np.empty((len(m),len(prior)))
    for k in range(len(prior)):
        diff=m-loc[k]
        s[:,k]=np.log(prior[k])-.5*(np.linalg.slogdet(cov[k])[1]+np.einsum('ij,jk,ik->i',diff,np.linalg.inv(cov[k]),diff))
        for j,c in enumerate(prob[k]):
            s[:,k]+=np.log(c[h[:,j]])
    return s

def run(state,rows):
    x,h=features(rows,state['categories'])
    ref=state['reference']
    joint_ref=joint(ref['scale'].transform(x),h,ref['loc'],ref['covariances'],ref['probabilities'],ref['priors'])
    old=logsumexp(joint_ref[:,2:],axis=1)-logsumexp(joint_ref[:,:2],axis=1)
    m=(x-state['mean'])/state['sd']
    densities=joint(m,h,state['loc'],state['cov'],state['probs'],state['priors'])
    design=np.column_stack([m,np.log1p(h[:,3]),np.log1p(h[:,4]),h[:,2],h[:,5],h[:,0]/4])
    design=(design-state['central'])/state['scale']
    w=state['w'];k=len(state['priors'])
    probability=np.sum(softmax(densities,axis=1)*expit(w[:k]+(design@w[k:])[:,None]),axis=1)
    return expit((1-state['blend'])*old+state['blend']*logit(probability.clip(1e-9,1-1e-9)))
if __name__=='__main__':
    frame=pd.read_csv(sys.argv[1])
    pd.DataFrame({'id':frame.id,'fake':run(joblib.load(here/'model5.joblib'),frame)}).to_csv(sys.argv[2],index=False)

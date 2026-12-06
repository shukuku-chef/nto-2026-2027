from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common import ROOT
from modelio import save_verified
from mixture import features,mixture
import numpy as np
from scipy.special import expit,logsumexp

def predict(model,df):
    x,c=features(df,model['categories'])
    x=model['scale'].transform(x)
    k=model['K']; score=np.empty((len(df),2*k))
    for j in range(2*k):
        diff=x-model['loc'][j]; cov=model['covariances'][j]
        score[:,j]=np.log(model['priors'][j])-.5*np.linalg.slogdet(cov)[1]-.5*np.einsum('ij,jk,ik->i',diff,np.linalg.inv(cov),diff)
        for col,p in enumerate(model['probabilities'][j]): score[:,j]+=np.log(p[c[:,col]])
    return expit(logsumexp(score[:,k:],axis=1)-logsumexp(score[:,:k],axis=1))
if __name__=='__main__':
    from common import inputs
    train,test,_=inputs(5)
    state=mixture(train,test,2,return_state=True)
    save_verified(Path(__file__).parent,'v2',state,predict,test,ROOT/'outbox/C_5_v2.csv','fake',{'components_per_class':2,'covariance_ridge':.025,'categorical_smoothing':1.5})

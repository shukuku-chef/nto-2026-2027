"""Frozen rater-threshold correction; prediction needs only review covariates."""
from predict5 import *
def irt_predict(s,rows):
    ref=s['reference'];u,c=features(rows,ref['categories'])
    joint_ref=joint(ref['scale'].transform(u),c,ref['loc'],ref['covariances'],ref['probabilities'],ref['priors'])
    old=logsumexp(joint_ref[:,2:],axis=1)-logsumexp(joint_ref[:,:2],axis=1)
    raw=np.column_stack([u,np.log1p(c[:,[1,3,4]]),c[:,[0,2,5]],np.sin(c[:,6]*np.pi/12),np.cos(c[:,6]*np.pi/12)])
    rr=((raw-s['mean'])/s['scale']).clip(-4,4);j,k=np.tril_indices(7,-1)
    x=np.column_stack([rr,.25*rr[:,j]*rr[:,k],.25*rr[:,:7]**2])
    return expit(old+x@s['w'])
if __name__=='__main__':
    df=pd.read_csv(sys.argv[1])
    pp=irt_predict(joblib.load(here/'model5_irt.joblib'),df)
    pd.DataFrame({'id':df.id,'fake':pp}).to_csv(sys.argv[2],index=False)

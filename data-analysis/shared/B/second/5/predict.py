from views import *
import joblib
from predict5 import joint
def infer(frame,s):
    u,c=features(frame,s['categories']);x=(u-s['mu'])/s['sd']
    z,im,iu=np.array([(z,i,j) for z in range(2) for i in range(2) for j in range(2)]).T
    sc=np.log(s['mass'])+density(s['msg'],x[:,:2],c[:,s['idx_msg']])[:,2*z+im]+density(s['user'],x[:,2:],c[:,s['idx_user']])[:,2*z+iu]
    newer=logsumexp(sc[:,z==1],axis=1)-logsumexp(sc[:,z==0],axis=1)
    ir=s['irt'];ref=ir['reference']
    sc=joint(ref['scale'].transform(u),c,ref['loc'],ref['covariances'],ref['probabilities'],ref['priors'])
    old=logsumexp(sc[:,2:],axis=1)-logsumexp(sc[:,:2],axis=1)
    raw=np.column_stack([u,np.log1p(c[:,[1,3,4]]),c[:,[0,2,5]],np.sin(c[:,6]*np.pi/12),np.cos(c[:,6]*np.pi/12)])
    rr=((raw-ir['mean'])/ir['scale']).clip(-4,4);j,k=np.tril_indices(7,-1)
    h=np.column_stack([rr,.25*rr[:,j]*rr[:,k],.25*rr[:,:7]**2])
    return expit(old+h@ir['w']+.35*(newer-old))
if __name__=='__main__':
    df=pd.read_csv(sys.argv[1]);p=infer(df,joblib.load(outdir/'model.joblib'))
    pd.DataFrame({'id':df.id,'fake':p}).to_csv(sys.argv[2],index=False)

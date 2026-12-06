"""Estimate rater-specific response thresholds and slopes on a shared latent severity scale."""
from reviews import *
from scipy.optimize import minimize
from scipy.special import expit,logit
def irt(a,b,save_state=False):
    # Fit the evidence model on disjoint inner folds before adjusting it against noisy responses.
    n=len(a);oof=np.empty(n)
    for it,iv in StratifiedKFold(3,shuffle=True,random_state=11017).split(a,a.annotator_id+a.fake.astype(str)):
        oof[iv]=mixture(a.iloc[it],a.iloc[iv],2)
    orig=mixture(a,b,2)
    full=pd.concat([a,b],ignore_index=True);u,c=features(full,sorted(a.category.unique()))
    raw=np.column_stack([u,np.log1p(c[:,[1,3,4]]),c[:,[0,2,5]],np.sin(c[:,6]*np.pi/12),np.cos(c[:,6]*np.pi/12)])
    raw=(raw-raw[:n].mean(0))/raw[:n].std(0)
    # The signal correction can vary with difficulty and interactions of the five strongest measurements.
    rr=raw.clip(-4,4);j,k=np.tril_indices(7,-1)
    x=np.column_stack([rr,.25*rr[:,j]*rr[:,k],.25*rr[:,:7]**2])
    dim=x.shape[1];names,g=np.unique(a.annotator_id,return_inverse=True)
    y=a.fake.to_numpy();ng=len(names)
    corr=a.groupby('annotator_id').apply(lambda d:d.fake.corr(d.reviewer_reviews),include_groups=False).reindex(names).to_numpy()
    orient=np.where(corr<-.1,-1,1)
    target=np.where(orient[g]<0,1-y,y)
    init=np.r_[np.zeros(dim),np.zeros(ng),np.zeros(ng),np.full(ng,logit(.13/.48)),np.full(ng,logit(.13/.48))]
    def objective(t):
        w=t[:dim];d,s,fl,ce=np.split(t[dim:],4)
        scale=np.exp(s[g]);lo=.48*expit(fl[g]);miss=.48*expit(ce[g])
        h=oof+x[:n]@w
        z=expit(scale*(h-d[g]))
        prob=np.clip(lo+(1-lo-miss)*z,1e-10,1-1e-10)
        v=(prob-target)/(prob*(1-prob))
        deriv=v*(1-lo-miss)*z*(1-z)
        gw=x[:n].T@(deriv*scale)+100*w
        gd=np.bincount(g,weights=-deriv*scale)+6*d
        gs=np.bincount(g,weights=deriv*scale*(h-d[g]))+12*s
        gf=np.bincount(g,weights=v*(1-z)*lo*(1-lo/.48))+1.5*(fl-init[dim+2*ng:dim+3*ng])
        gc=np.bincount(g,weights=-v*z*miss*(1-miss/.48))+1.5*(ce-init[-ng:])
        reg=50*w@w+3*d@d+6*s@s+.75*((t[dim+2*ng:]-init[dim+2*ng:])**2).sum()
        return -np.where(target,np.log(prob),np.log1p(-prob)).sum()+reg,np.r_[gw,gd,gs,gf,gc]
    opt=minimize(objective,init,method='L-BFGS-B',jac=True,options={'maxiter':160})
    if save_state:
        raw_unscaled=np.column_stack([u,np.log1p(c[:,[1,3,4]]),c[:,[0,2,5]],np.sin(c[:,6]*np.pi/12),np.cos(c[:,6]*np.pi/12)])
        return dict(mean=raw_unscaled[:n].mean(0),scale=raw_unscaled[:n].std(0),w=opt.x[:dim])
    delta=x[n:]@opt.x[:dim]
    return dict(C_5_v2=orig,irt=orig+delta,irt25=orig+.25*delta)
if __name__=='__main__':run(irt,'5_irt.json')

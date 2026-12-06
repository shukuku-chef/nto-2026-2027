"""Fit graded class probabilities for shared latent review profiles using full observed likelihood."""
from reviews import *
from scipy.special import expit,logit
from scipy.optimize import minimize

def graded(a,b,save_state=False):
    # Incumbent also provides an orientation for the latent class and a reference for the ensemble.
    reference=mixture(a,b,2)
    u,c=features(a,sorted(a.category.unique()));v,d=features(b,sorted(a.category.unique()))
    mean=u.mean(0);sd=u.std(0)
    u=(u-mean)/sd;v=(v-mean)/sd
    y=a.fake.to_numpy();gn,g=np.unique(a.annotator_id,return_inverse=True)
    corr=a.groupby('annotator_id').apply(lambda q:q.fake.corr(q.reviewer_reviews),include_groups=False).reindex(gn).to_numpy()
    fp=np.clip(.5-corr,.04,.96);tp=np.clip(.5+corr,.04,.96)
    k=6
    factor=(-u[:,0]-u[:,1]-u[:,2]+u[:,3]+np.log1p(a.reviewer_reviews)).to_numpy()
    rank=pd.Series(factor).rank(pct=True).to_numpy()
    r=softmax(-50*(rank[:,None]-(np.arange(k)+.5)/k)**2,axis=1)
    # A profile can generate both ordinary and fake reviews. Within-profile variation enters the logit.
    def design(m,h):
        return np.column_stack([m,np.log1p(h[:,3]),np.log1p(h[:,4]),h[:,2],h[:,5],h[:,0]/4])
    x=design(u,c);xv=design(v,d)
    central=x.mean(0);scale=x.std(0);x=(x-central)/scale;xv=(xv-central)/scale
    w=np.r_[np.linspace(-4,4,k),np.zeros(x.shape[1])]
    sizes=[5,8,2,30,13,2,24,6]
    for it in range(70):
        mass=r.sum(0)+1e-8
        loc=r.T@u/mass[:,None]
        cov=[];probs=[]
        for j in range(k):
            dif=u-loc[j];cov.append((dif.T*r[:,j])@dif/mass[j]+np.eye(4)*.03)
            probs.append([])
            for col,s in enumerate(sizes):
                counts=np.bincount(c[:,col],weights=r[:,j],minlength=s)+2
                probs[j].append(counts/counts.sum())
        def log_density(m,h):
            s=np.zeros((len(m),k))
            for j in range(k):
                diff=m-loc[j];s[:,j]=np.log(mass[j]/len(u))-.5*(np.linalg.slogdet(cov[j])[1]+np.einsum('ij,jk,ik->i',diff,np.linalg.inv(cov[j]),diff))
                for col in range(len(sizes)):s[:,j]+=np.log(probs[j][col][h[:,col]])
            return s
        prior=expit(w[:k]+(x@w[k:])[:,None])
        yes=np.where(y,tp[g],1-tp[g]);no=np.where(y,fp[g],1-fp[g])
        noisy=prior*yes[:,None]+(1-prior)*no[:,None]
        r=softmax(log_density(u,c)+np.log(noisy),axis=1)
        z=prior*yes[:,None]/noisy
        pos=np.sum(r*z,axis=1)
        for ww,arr in [(pos,tp),(1-pos,fp)]:
            arr[:]=(np.bincount(g,weights=ww*y)+2)/(np.bincount(g,weights=ww)+4)
        def obj(beta):
            eta=beta[:k]+(x@beta[k:])[:,None]
            delta=r*(expit(eta)-z)
            reg=np.r_[np.full(k,.45),np.full(x.shape[1],5.)]
            return np.sum(r*(np.logaddexp(0,eta)-z*eta))+.5*np.dot(reg,beta**2),np.r_[delta.sum(0),x.T@delta.sum(1)]+reg*beta
        w=minimize(obj,w,jac=True,method='L-BFGS-B',options={'maxiter':12}).x
    prior=expit(w[:k]+(xv@w[k:])[:,None])
    pp=(softmax(log_density(v,d),axis=1)*prior).sum(1)
    odds=logit(pp.clip(1e-9,1-1e-9))
    if save_state:
        return dict(categories=sorted(a.category.unique()),mean=mean,sd=sd,central=central,scale=scale,loc=loc,cov=cov,probs=probs,priors=mass/len(u),w=w,blend=.25,
                    reference=mixture(a,b,2,return_state=True))
    return dict(C_5_v2=reference,graded6=odds,blend25=.75*reference+.25*odds)
if __name__=='__main__':run(graded,'5_graded.json')

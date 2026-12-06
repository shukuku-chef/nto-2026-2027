"""Crossed hidden profile of the reviewer and hidden style of the review, conditional on true class."""
from pathlib import Path
import os,sys,json
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='2'
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'top2'))
from reviews import *
from scipy.special import expit,logit
from scipy.optimize import minimize
outdir=Path(__file__).resolve().parent

def fitted_view(x,c,r,sizes):
    mass=r.sum(0)+1e-8
    mu=r.T@x/mass[:,None];cov=[];probs=[]
    for k in range(r.shape[1]):
        d=x-mu[k]
        cov.append((d.T*r[:,k])@d/mass[k]+np.eye(x.shape[1])*.035)
        pp=[]
        for j,s in enumerate(sizes):
            count=np.bincount(c[:,j],weights=r[:,k],minlength=s)+1.2
            pp.append(count/count.sum())
        probs.append(pp)
    return mu,cov,probs
def density(state,x,c):
    mu,cov,p=state
    out=np.zeros((len(x),len(mu)))
    for k in range(len(mu)):
        d=x-mu[k];out[:,k]=-.5*(np.linalg.slogdet(cov[k])[1]+np.einsum('ij,jk,ik->i',d,np.linalg.inv(cov[k]),d))
        for j,f in enumerate(p[k]):out[:,k]+=np.log(f[c[:,j]])
    return out
def fit(a,b,save_state=False):
    base=mixture(a,b,2)
    u,c=features(a,sorted(a.category.unique()));v,d=features(b,sorted(a.category.unique()))
    mean=u.mean(0);sd=u.std(0);u=(u-mean)/sd;v=(v-mean)/sd
    y=a.fake.to_numpy();gn,g=np.unique(a.annotator_id,return_inverse=True)
    corr=a.groupby('annotator_id').apply(lambda d:d.fake.corr(d.reviewer_reviews),include_groups=False).reindex(gn).to_numpy()
    flag=np.where(abs(corr[g])>.12,np.where(corr[g]<0,1-y,y)*.84+.08,.5)
    # Both views have two styles within each true class; their frequencies can covary.
    msg_cols=[0,1,2,4,5,6,7];author_cols=[3]
    msg_hint=expit(-.65*(u[:,0]+u[:,1])+.35*np.log1p(c[:,4]))
    user_hint=expit((u[:,3]-u[:,2])*.65)
    labels=np.array([(z,i,j) for z in range(2) for i in range(2) for j in range(2)])
    z,im,iu=labels.T
    weights=np.where(z,flag[:,None],1-flag[:,None])*np.where(im,msg_hint[:,None],1-msg_hint[:,None])*np.where(iu,user_hint[:,None],1-user_hint[:,None])
    def vieww(r,idx):return np.stack([r[:,idx==j].sum(1) for j in range(4)],1)
    for it in range(80):
        mass=weights.sum(0)
        # Shared emission tables preserve all possible pairings without creating eight arbitrary densities.
        msg=fitted_view(u[:,:2],c[:,msg_cols],vieww(weights,z*2+im),[5,8,2,13,2,24,6])
        usr=fitted_view(u[:,2:],c[:,author_cols],vieww(weights,z*2+iu),[30])
        def score(X,C):
            return np.log(mass/mass.sum())+density(msg,X[:,:2],C[:,msg_cols])[:,z*2+im]+density(usr,X[:,2:],C[:,author_cols])[:,z*2+iu]
        p=weights[:,z==1].sum(1)
        def noise(w):return (np.bincount(g,weights=w*y)+1)/(np.bincount(g,weights=w)+2)
        fp,tp=noise(1-p),noise(p)
        observed=np.where(y[:,None],np.stack([fp[g],tp[g]],1),1-np.stack([fp[g],tp[g]],1))
        joint=score(u,c)+np.log(observed[:,z])
        new=softmax(joint,axis=1)
        if abs(new-weights).mean()<1e-6:break
        weights=new
    if save_state:
        return dict(mu=mean,sd=sd,categories=sorted(a.category.unique()),mass=mass/mass.sum(),msg=msg,user=usr,idx_msg=msg_cols,idx_user=author_cols)
    sc=score(v,d)
    new=logsumexp(sc[:,z==1],axis=1)-logsumexp(sc[:,z==0],axis=1)
    return dict(C_5_v2=base,views=new,blend20=.8*base+.2*new,blend50=.5*(base+new))
if __name__=='__main__':
    a=audit.train;report={};out=a[['id','annotator_id','fake']].copy()
    for seed in [17,55109]:
        vals={}
        for tr,va in StratifiedKFold(4,shuffle=True,random_state=seed).split(a,a.annotator_id+a.fake.astype(str)):
            aa,bb=a.iloc[tr],a.iloc[va]
            sel=~bb.annotator_id.isin(['A03','A07'])
            for k,p in fit(aa,bb).items():vals.setdefault(k,[]).append(roc_auc_score(bb.fake[sel],p[sel]))
        report[str(seed)]=vals;print(seed,{k:np.mean(v) for k,v in vals.items()},flush=True)
    for g in sorted(a.annotator_id.unique()):
        m=a.annotator_id.eq(g)
        for k,p in fit(a[~m],a[m]).items():out.loc[m,k]=p
    report['loa']=audit.report(out);report['scenarios']=evaluate(out)
    (outdir/'metrics.json').write_text(json.dumps(report,indent=2))

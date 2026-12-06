"""Audit censored continuous measurements and heavy-tailed within-component densities."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.special import logsumexp,gammaln,log_ndtr
from sklearn.model_selection import StratifiedKFold
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'5'))
import audit
from mixture import features,mixture
from scenarios import evaluate

def predict(a,b):
    state=mixture(a,b,2,return_state=True)
    u,c=features(b,state['categories'])
    u=state['scale'].transform(u)
    score=np.empty((len(b),4));censor=np.zeros_like(score);tail=np.zeros_like(score)
    # The upper limits of the ageing and share variables recur as point masses in the supplied sensor fields.
    caps={2:b.reviewer_age_days.to_numpy()>=3000,3:b.reviewer_5star_share.to_numpy()>=100}
    for k in range(4):
        cov=state['covariances'][k];mu=state['loc'][k];dev=u-mu;pr=np.linalg.inv(cov)
        dist=np.einsum('ij,jk,ik->i',dev,pr,dev)
        score[:,k]=np.log(state['priors'][k])-.5*(np.linalg.slogdet(cov)[1]+dist)
        for col,prob in enumerate(state['probabilities'][k]):
            score[:,k]+=np.log(prob[c[:,col]])
        # Gaussian conditional survival probability replaces boundary point density.
        for j,saturated in caps.items():
            conditional_sd=1/np.sqrt(pr[j,j])
            residual=(dev@pr[:,j])/np.sqrt(pr[j,j])
            corr=log_ndtr(-residual)+.5*residual**2+.5*np.log(2*np.pi)+np.log(conditional_sd)
            censor[saturated,k]+=corr[saturated]
        df=12;dim=u.shape[1]
        # Hold the component covariance fixed when replacing Gaussian tails by Student t.
        mult=(df-2)/df
        tail[:,k]=.5*dist-.5*dim*np.log(mult)-.5*(df+dim)*np.log1p(dist/(df*mult))
    def odds(array):
        return logsumexp(array[:,2:],axis=1)-logsumexp(array[:,:2],axis=1)
    return dict(base=odds(score),censor=odds(score+.5*censor),student=odds(score+.35*tail),both=odds(score+.5*censor+.35*tail))
if __name__=='__main__':
    a=audit.train
    out=a[['id','annotator_id','fake']].copy()
    for g in sorted(a.annotator_id.unique()):
        m=a.annotator_id.eq(g)
        for k,p in predict(a[~m],a[m]).items():
            out.loc[m,k]=p
    out=out.rename(columns={'base':'C_5_v2'})
    ind=audit.report(out);sc=evaluate(out)
    # Predefined difficult cases with capped measurements are evaluated separately.
    clipped=(a.reviewer_age_days>=3000)|(a.reviewer_5star_share>=100)
    slices={}
    for name,m in [('clipped',clipped),('ordinary',~clipped)]:
        grp=out[m];mask=grp.annotator_id.ne('A07')
        grp=grp[mask]
        labels=np.where(grp.annotator_id.eq('A03'),1-grp.fake,grp.fake)
        slices[name]={'n':len(grp),**{c:audit.roc_auc_score(labels,grp[c]) for c in ['C_5_v2','censor','student','both']}}
    result=dict(individual=ind,scenarios=sc,slices=slices)
    (here/'5.json').write_text(json.dumps(result,indent=2))
    print({k:v['macro_oriented_nonrandom'] for k,v in ind.items()})

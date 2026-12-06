"""Chow–Liu conditional-dependence forest regularizes the incumbent latent components."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='2'
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.special import softmax,logsumexp
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'5'))
import audit
from mixture import mixture,features
from scenarios import evaluate

def enhanced(a,b,save=False):
    state=mixture(a,b,2,return_state=True)
    full=pd.concat([a,b],ignore_index=True);n=len(a)
    u,c=features(full,state['categories']);u=state['scale'].transform(u)
    score=np.empty((len(full),4))
    for k in range(4):
        cov=state['covariances'][k];dev=u-state['loc'][k]
        score[:,k]=np.log(state['priors'][k])-.5*(np.linalg.slogdet(cov)[1]+np.einsum('ij,jk,ik->i',dev,np.linalg.inv(cov),dev))
        for j,prob in enumerate(state['probabilities'][k]):score[:,k]+=np.log(prob[c[:,j]])
    fp_tp=np.array(state['annotator_p_positive'])[pd.Categorical(a.annotator_id,categories=state['annotator_names']).codes]
    ry=np.where(a.fake.to_numpy()[:,None],fp_tp,1-fp_tp)
    r=softmax(score[:n]+np.log(np.repeat(ry,2,axis=1)),axis=1)
    # Continuous marginals already have joint Gaussians; do not score dependencies between them twice.
    cols=[];lengths=[]
    for j in range(4):
        edges=np.unique(np.quantile(u[:n,j],[.15,.35,.55,.75,.9]))
        cols.append(np.searchsorted(edges,u[:,j]));lengths.append(len(edges)+1)
    for j in range(c.shape[1]):
        d=c[:,j].copy()
        if j==3:d=np.digitize(d,[2,4,6,9,13,20])
        if j==4:d=np.minimum(d,5)
        if j==6:d=d//3
        cols.append(d);lengths.append(int(d[:n].max())+1)
    edges={};D=len(cols)
    importance=np.zeros((D,D))
    for i in range(D):
        for j in range(max(4,i+1),D):
            x1,x2=cols[i],cols[j];s1,s2=lengths[i],lengths[j]
            flat=x1*s2+x2
            ratios=[];gain=0.
            for k in range(4):
                counts=np.bincount(flat[:n],weights=r[:,k],minlength=s1*s2).reshape(s1,s2)
                denom=counts.sum()
                row=(counts.sum(1)+.5)/(denom+.5*s1)
                col=(counts.sum(0)+.5)/(denom+.5*s2)
                independent=row[:,None]*col
                pair=(counts+120*independent)/(denom+120)
                lr=np.log(pair/independent)
                ratios.append(lr[x1,x2])
                gain+=np.sum(counts*lr)-.5*(s1-1)*(s2-1)
            importance[i,j]=importance[j,i]=max(gain,0)
            edges[i,j]=np.column_stack(ratios)
    tree=minimum_spanning_tree(-importance).tocoo()
    adjust=np.zeros_like(score)
    for i,j in zip(tree.row,tree.col):
        adjust+=edges[min(i,j),max(i,j)]
    def odds(sc):return logsumexp(sc[n:,2:],axis=1)-logsumexp(sc[n:,:2],axis=1)
    return dict(C_5_v2=odds(score),forest25=odds(score+.25*adjust),forest65=odds(score+.65*adjust))
def run(model_fn,filename):
    a=audit.train
    primary={};out=a[['id','annotator_id','fake']].copy()
    for tr,va in StratifiedKFold(4,shuffle=True,random_state=17).split(a,a.annotator_id+a.fake.astype(str)):
        aa,bb=a.iloc[tr],a.iloc[va]
        corr=aa.groupby('annotator_id').apply(lambda d:d.fake.corr(d.reviewer_reviews),include_groups=False)
        use=bb.annotator_id.map(corr)>.12
        for model,p in model_fn(aa,bb).items():primary.setdefault(model,[]).append(roc_auc_score(bb.fake[use],p[use]))
    for g in sorted(a.annotator_id.unique()):
        m=a.annotator_id.eq(g)
        for k,p in model_fn(a[~m],a[m]).items():out.loc[m,k]=p
    result=dict(primary=primary,loa=audit.report(out),scenarios=evaluate(out))
    (here/filename).write_text(json.dumps(result,indent=2))
    print({k:np.mean(v) for k,v in primary.items()},flush=True)
if __name__=='__main__':run(enhanced,'5_forest.json')

"""Nested cross-fitting of a noisy-label teacher and gradient-boosted student."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='2'
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'5'))
import audit
from mixture import mixture
from scenarios import evaluate

def cell(frame,q):
    # Near the decision boundary and duplicate/link signals may change rater behavior.
    uncertain=np.abs(q-.5)<.3
    visible=(frame.has_link.to_numpy()==1)|(frame.similar_reviews.to_numpy()>=2)
    return 2*uncertain.astype(int)+visible.astype(int)

def fit_error_model(a,q):
    groups,g=np.unique(a.annotator_id,return_inverse=True)
    y=a.fake.to_numpy()
    idx=g*4+cell(a,q)
    z=q.copy()
    for _ in range(25):
        errs=[]
        for w in [1-z,z]:
            ng=np.bincount(g,weights=w,minlength=len(groups))
            pg=(2+np.bincount(g,weights=w*y,minlength=len(groups)))/(4+ng)
            nc=np.bincount(idx,weights=w,minlength=len(groups)*4)
            outcomes=np.bincount(idx,weights=w*y,minlength=len(groups)*4)
            errs.append((outcomes+50*np.repeat(pg,4))/(nc+50))
        fp,tp=[v[idx] for v in errs]
        label_bayes=np.where(y,tp/fp,(1-tp)/(1-fp))
        z=expit(logit(q)+np.log(label_bayes))
    return groups,errs

def soft_targets(a,b):
    # No review in b was used to fit its teacher, scalers, error rates, or noise-cell parameters.
    teacher=mixture(a,pd.concat([a,b],ignore_index=True),2)
    q=expit(teacher).clip(1e-8,1-1e-8)
    groups,errs=fit_error_model(a,q[:len(a)])
    prior=q[len(a):]
    gid=pd.Categorical(b.annotator_id,categories=groups).codes
    assert (gid>=0).all()
    idx=gid*4+cell(b,prior)
    fp,tp=[v[idx] for v in errs]
    y=b.fake.to_numpy()
    r=expit(logit(prior)+np.where(y,np.log(tp/fp),np.log((1-tp)/(1-fp))))
    return r,prior

def design(frame):
    x=frame.drop(columns=['fake','annotator_id','id'])
    x=pd.get_dummies(x,dtype=float)
    return x

def fold(a,b):
    soft=np.empty(len(a));oof=np.empty(len(a))
    for tr,va in StratifiedKFold(3,shuffle=True,random_state=7919).split(a,a.annotator_id+a.fake.astype(str)):
        soft[va],oof[va]=soft_targets(a.iloc[tr],a.iloc[va])
    pred=mixture(a,b,2)
    # Student learns nonlinear interactions and a cross-fitted correction to its teacher.
    x=design(a);v=design(b).reindex(columns=x.columns,fill_value=0)
    settings=dict(max_iter=100,max_leaf_nodes=9,learning_rate=.045,l2_regularization=7,
                  min_samples_leaf=65,early_stopping=False,random_state=719)
    reg=HistGradientBoostingRegressor(**settings).fit(x,soft)
    standalone=reg.predict(v).clip(1e-6,1-1e-6)
    xt=x.assign(teacher=oof);vt=v.assign(teacher=expit(pred))
    res=HistGradientBoostingRegressor(**settings).fit(xt,soft-oof)
    delta=res.predict(vt)
    corrected=(expit(pred)+.25*delta).clip(1e-8,1-1e-8)
    return dict(C_5_v2=pred,soft_boost=logit(standalone),residual_boost=logit(corrected))
if __name__=='__main__':
    a=audit.train
    oof=a[['id','annotator_id','fake']].copy()
    primary={}
    for i,(tr,va) in enumerate(StratifiedKFold(4,shuffle=True,random_state=17).split(a,a.annotator_id+a.fake.astype(str))):
        train,valid=a.iloc[tr],a.iloc[va]
        corr=train.groupby('annotator_id').apply(lambda d:d.fake.corr(d.reviewer_reviews),include_groups=False)
        use=valid.annotator_id.map(corr)>.12
        for model,p in fold(train,valid).items():
            primary.setdefault(model,[]).append(roc_auc_score(valid.fake[use],p[use]))
        print('primary',i,flush=True)
    for group in sorted(a.annotator_id.unique()):
        m=a.annotator_id.eq(group)
        for k,p in fold(a[~m],a[m]).items():
            oof.loc[m,k]=p
        print('held out',group,flush=True)
    out=dict(primary=primary,loa=audit.report(oof),scenarios=evaluate(oof))
    (here/'5_distill.json').write_text(json.dumps(out,indent=2))
    print({k:np.mean(v) for k,v in primary.items()})

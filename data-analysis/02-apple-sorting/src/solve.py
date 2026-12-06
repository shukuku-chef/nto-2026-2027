import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='2'
from pathlib import Path
import json
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression,LinearRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

root=Path(__file__).resolve().parents[3]
data=root/'data/2'
a,b=[pd.read_csv(data/f'{n}.csv') for n in ('train','test')]
y=a.spoiled
def common(d):
    return pd.get_dummies(d.drop(columns=['id','spoiled'],errors='ignore'),dtype=float)
def features(d,beta,phase):
    z=common(d)
    z['ethylene']=np.log(z.ethylene.clip(lower=0.02))-beta*(z.temperature-4)
    z['spots']=np.log1p(z.spots)
    z['thermal_excess']=(z.temperature-6).clip(lower=0) if phase=='fit' else 0.
    return z.drop(columns='temperature')
def fit(tr,target):
    w=common(tr).drop(columns='ethylene')
    beta=LinearRegression().fit(w,np.log(tr.ethylene.clip(lower=0.02))).coef_[w.columns.get_loc('temperature')]
    model=make_pipeline(StandardScaler(),LogisticRegression(C=0.3,max_iter=1000))
    model.fit(features(tr,beta,'fit'),tr.spoiled)
    return model.predict_proba(features(target,beta,'line'))[:,1],beta
scores={'baseline':[],'corrected':[],'baseline_original_cold':[],'corrected_original_cold':[]}
for fold,(tr,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=19).split(a,y)):
    train=a.iloc[tr]
    # Cold-store controls have little thermal damage. Model the queue by reassigning scan temperatures.
    val=a.iloc[va].query('temperature <= 6').copy()
    sim=val.copy()
    old=sim.temperature.copy()
    sim['temperature']=b.temperature.sample(len(sim),replace=True,random_state=101+fold).to_numpy()
    _,beta=fit(train,val)
    sim['ethylene']*=np.exp(beta*(sim.temperature-old))
    baseline=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000)).fit(common(train),train.spoiled)
    for d,suffix in [(sim,''),(val,'_original_cold')]:
        for name,p in [('baseline',baseline.predict_proba(common(d))[:,1]),('corrected',fit(train,d)[0])]:
            scores[name+suffix].append(roc_auc_score(d.spoiled,p))
p,beta=fit(a,b)
sub=pd.read_csv(data/'sample_submission.csv')
assert sub.id.equals(b.id)
sub['spoiled']=p
out=root/'outbox/B_2_v1'
sub.to_csv(out.with_suffix('.csv'),index=False)
info=dict(task=2,metric='ROC-AUC on cold held-out fruit with simulated scan-temperature shift',fold_scores=scores,cv={k:np.mean(v) for k,v in scores.items()},rows=len(sub),method='logistic, thermal nuisance term and ethylene adjustment',ethylene_coefficient=beta)
out.with_suffix('.json').write_text(json.dumps(info,indent=2))
print(info)

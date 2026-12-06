"""Audit regularized smooth corrections to observed fruit measurements."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='2'
import json
from pathlib import Path
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold,GroupKFold
from sklearn.preprocessing import StandardScaler,SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
# Author's previously confirmed counts model, evaluated on the same official CSVs.
from counts_features import matrices,posterior
root=Path(__file__).resolve().parents[3]
data=root/'data/2'
train,test=[pd.read_csv(data/f'{n}.csv') for n in ('train','test')]
frame=pd.concat([train.drop(columns='spoiled'),test],ignore_index=True)
n=len(train)
y=train.spoiled.to_numpy()
cold=(train.temperature<=6)&(train.storage_days>=10)
cells=frame.variety+'_'+(frame.storage_days//10).astype(str)
weights=cells[:n][cold].map(cells[n:].value_counts(normalize=True)/cells[:n][cold].value_counts(normalize=True))
splits={str(i):StratifiedKFold(5,shuffle=True,random_state=i).split(train,y) for i in (1723,2011,9871)}
splits['by_day']=GroupKFold(5).split(train,y,train.storage_days)
def design(tr,state=None):
    x,z,_=matrices(frame,tr,state)
    counts=posterior(z,frame.spots.to_numpy(),tr,state)
    count_scaler=StandardScaler().fit(counts[tr])
    counts=.5*count_scaler.transform(counts)
    x=np.column_stack([x,counts]);z=np.column_stack([z,counts])
    # Smooth measurement effects and interactions between imperfect maturity indicators.
    phys=z[:,[0,1,3,4,5,6,-4,-2,-1]]
    spl=make_pipeline(SplineTransformer(n_knots=4,knots='quantile',include_bias=False),StandardScaler())
    smooth=spl.fit(phys[tr]).transform(phys)
    if state is not None:
        state.update(count_scaler=count_scaler,spline=spl)
    sm=phys[:,[0,2,3,5,6,7]]
    jj,kk=np.tril_indices(sm.shape[1],-1)
    products=np.clip(sm[:,jj]*sm[:,kk],-8,8)
    return x,z,smooth,products
configs=[(0,0),(.02,0),(.05,0),(.1,0),(.03,.03),(.05,.05),(.03,.08)]
if __name__=="__main__":
    out={}
    test_p=[]
    for key,folds in splits.items():
        oof=np.zeros((n,len(configs)))
        for tr,va in folds:
            x,z,sm,inter=design(tr)
            hold=[]
            for j,(w,u) in enumerate(configs):
                xx=np.column_stack([x,w*sm,u*inter]);zz=np.column_stack([z,w*sm,u*inter])
                model=LogisticRegression(C=1,max_iter=500).fit(xx[tr],y[tr])
                p=model.predict_proba(zz)[:,1]
                oof[va,j]=p[va]
                hold.append(p[n:])
            test_p.append(np.column_stack(hold))
        out[key]=[roc_auc_score(y[cold],p[cold],sample_weight=weights) for p in oof.T]
        print(key,out[key],flush=True)
    j=int(np.argmax(out['1723']))
    gains=[scores[j]-scores[0] for scores in list(out.values())[1:]]
    selected=bool(j and min(gains)>0 and np.mean(gains)>.00015)
    report=dict(task=2,configs=configs,weighted_oof=out,selected_index=j,accepted=selected,held_out_gains=gains,rows=len(test))
    (root/'work/B/2/refinement.json').write_text(json.dumps(report,indent=2))
    if selected:
        sub=pd.read_csv(data/'sample_submission.csv')
        assert sub.id.equals(test.id)
        sub.spoiled=np.mean(test_p,axis=0)[:,j]
        sub.to_csv(root/'outbox/B_2_v2.csv',index=False)
        (root/'outbox/B_2_v2.json').write_text(json.dumps(report,indent=2))

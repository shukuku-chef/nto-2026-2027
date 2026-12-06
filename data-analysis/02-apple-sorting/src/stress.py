"""Paired OOF assessment under alternative line-temperature mechanisms."""
import json
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
import refine

train,test,root=refine.train,refine.test,refine.root
base=refine.frame.copy()
n=len(train)
rng=np.random.default_rng(20261130)
t_new=rng.choice(test.temperature,n,replace=True)
# Retain a random mix of historic temperature and independent queue temperature.
scenarios={
    'cold_original':(0,0,True),
    'queue_no_gas_response':(1,0,True),
    'queue_measured_gas_response':(1,.015,True),
    'queue_strong_gas_response':(1,.04,True),
    'mixed_stores_partial_queue':(.6,.015,False),
    'mixed_stores_full_queue':(1,.015,False),
}
def paired_auc(y,old,new,w):
    """Weighted DeLong placement influence with independent observations."""
    def placements(p,cls):
        keep=y==cls
        order=np.argsort(p[keep])
        values=p[keep][order]
        weights=w[keep][order]
        sums=np.r_[0,np.cumsum(weights)]/weights.sum()
        other=p[~keep]
        avg=(sums[np.searchsorted(values,other,'left')]+sums[np.searchsorted(values,other,'right')])*.5
        return avg if cls==0 else 1-avg
    auc=[roc_auc_score(y,p,sample_weight=w) for p in (old,new)]
    variance=0
    for cls in (0,1):
        weight=w[y!=cls]
        delta=placements(new,cls)-placements(old,cls)
        centered=delta-np.average(delta,weights=weight)
        variance+=np.sum((weight*centered)**2)/weight.sum()**2
    se=np.sqrt(variance)
    diff=auc[1]-auc[0]
    return dict(n=len(y),old=auc[0],new=auc[1],delta=diff,ci95=[diff-1.96*se,diff+1.96*se])
scores={}
for label,(fraction,slope,use_cold) in scenarios.items():
    modified=train.drop(columns='spoiled').copy()
    target=(1-fraction)*modified.temperature+fraction*t_new
    modified.ethylene*=np.exp(slope*(target-modified.temperature))
    modified.temperature=target
    refine.frame=pd.concat([base,modified],ignore_index=True)
    oof=np.zeros((n,2))
    for tr,va in StratifiedKFold(5,shuffle=True,random_state=2011).split(train,train.spoiled):
        x,z,smooth,prod=refine.design(tr)
        for j,(w,u) in enumerate([(0,0),(.03,.08)]):
            design=np.column_stack([x,w*smooth,u*prod])
            simulated=np.column_stack([z,w*smooth,u*prod])
            model=LogisticRegression(C=1,max_iter=500).fit(design[tr],train.spoiled.iloc[tr])
            oof[va,j]=model.predict_proba(simulated[len(base)+va])[:,1]
    incl=train.storage_days>=10
    if use_cold:
        incl &= train.temperature<=6
    cells=refine.cells[:n][incl]
    w=cells.map(refine.cells[n:].value_counts(normalize=True)/cells.value_counts(normalize=True))
    scores[label]=paired_auc(train.spoiled[incl].to_numpy(),oof[incl,0],oof[incl,1],w.to_numpy())
    print(label,scores[label],flush=True)
(root/'work/B/2/stress.json').write_text(json.dumps(scores,indent=2))

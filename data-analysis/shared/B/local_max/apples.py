"""Fit within-temperature matched-pair risk slopes, then audit by source stratum."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='2'
import sys,json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold,StratifiedKFold
from sklearn.metrics import roc_auc_score
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'2'))
import refine
from scipy.special import expit
a,b=refine.train,refine.test
y=a.spoiled.to_numpy()
def weights(ix):
    cells=refine.cells.iloc[:len(y)][ix]
    return cells.map(refine.cells.iloc[len(y):].value_counts(normalize=True)/cells.value_counts(normalize=True)).to_numpy()
def evaluate(y,p,q,w):
    def ranks(pred,cls):
        select=y==cls
        ord=np.argsort(pred[select]); values=pred[select][ord]; c=np.r_[0,np.cumsum(w[select][ord])]/w[select].sum()
        r=(c[np.searchsorted(values,pred[~select],'left')]+c[np.searchsorted(values,pred[~select],'right')])*.5
        return r if cls==0 else 1-r
    auc=[roc_auc_score(y,s,sample_weight=w) for s in [p,q]]
    d=auc[1]-auc[0];var=0.
    for cls in (0,1):
        wn=w[y!=cls];delta=ranks(q,cls)-ranks(p,cls)
        var+=np.sum((wn*(delta-np.average(delta,weights=wn)))**2)/wn.sum()**2
    return dict(base=auc[0],candidate=auc[1],delta=d,ci95=[d-1.96*np.sqrt(var),d+1.96*np.sqrt(var)])
def score_pairs(train,val,seed):
    x,z,_,_=refine.design(train)
    base=LogisticRegression(C=1,max_iter=500).fit(x[train],y[train]).decision_function(z[val])
    # Comparing a case and a control from the same historical temperature band cancels its baseline odds.
    rng=np.random.default_rng(seed)
    temp=a.temperature.to_numpy()
    strata=np.digitize(temp[train],[2,4,6,8,10,12,14,16,18])
    pairs=[];w=[]
    for group in np.unique(strata):
        sel=train[strata==group];pos=sel[y[sel]==1];neg=sel[y[sel]==0]
        if not len(pos) or not len(neg):
            continue
        count=min(16000,len(pos)*len(neg))
        # Sample size correction approximates conditional information, downweighting nearly pure bands.
        pairs.append(z[rng.choice(pos,count)]-z[rng.choice(neg,count)])
        w.extend([len(pos)*len(neg)/len(sel)/count]*count)
    diff=np.vstack(pairs)
    xpair=np.concatenate([diff,-diff]); target=np.repeat([1,0],len(diff))
    model=LogisticRegression(C=1,max_iter=250,fit_intercept=False).fit(xpair,target,sample_weight=np.tile(w,2))
    match=model.decision_function(z[val])
    # A common offset makes raw fold scores comparable for pooled evaluation.
    match+=np.mean(base-match)
    return np.column_stack([base,.5*(base+match),match])
if __name__=='__main__':
    age=a.storage_days>=10;cold=(a.temperature<=6)&age
    slices={'cold':cold,'very_cold':cold&(a.temperature<=4),'older_cold':cold&(a.storage_days>45),'younger_cold':cold&(a.storage_days<=45),'mixed':age}
    splits={'seed_2011':StratifiedKFold(5,shuffle=True,random_state=2011).split(a,y),
            'day':GroupKFold(5).split(a,y,a.storage_days),'new_seed':StratifiedKFold(5,shuffle=True,random_state=29117).split(a,y)}
    report={}
    for split,folds in splits.items():
        p=np.zeros((len(a),3))
        for i,(tr,va) in enumerate(folds):
            p[va]=score_pairs(tr,va,5201+i)
        report[split]={name:{model:evaluate(y[ix],p[ix,0],p[ix,j],weights(ix)) for j,model in [(1,'half'),(2,'matched')]} for name,ix in slices.items()}
        print(split,{k:round(v['half']['delta'],5) for k,v in report[split].items()},flush=True)
    (here/'2.json').write_text(json.dumps(report,indent=2))

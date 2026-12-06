"""Partial-pooling experts for storage conditions; infer the gate from scan-stable measurements."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='2'
import sys,json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold,StratifiedKFold
from scipy.special import expit
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'local_max'))
import apples as benchmark
from apples import refine,a,b,y,evaluate,weights

def features(z):
    # Standardized log-gas, firmness, lesions and age summarize fruit measured by both scanner setups.
    cols=[0,3,4,5,6,-4,-2,-1]
    sub=z[:,cols].clip(-4,4)
    return np.column_stack([sub,sub**2/3])
def fit(tr,va):
    x,z,_,_=refine.design(tr)
    physical=features(z)
    base=LogisticRegression(C=1,max_iter=500).fit(x[tr],y[tr])
    ref=base.decision_function(z[va])
    segment=(a.temperature.to_numpy()>7).astype(float)
    # The observed historical regime acts only as supervision; the gate in deployment sees stable fields.
    gate=LogisticRegression(C=.08,max_iter=300).fit(physical[tr],segment[tr])
    prior=segment[tr].mean()
    gatep=gate.predict_proba(physical[va])[:,1]
    gatep=np.clip(gatep,.025,.975)
    predictions=[ref]
    for strength in [.10,.40]:
        # Warm storage can change which measurements are prognostic. Shrink deviations of the warm expert.
        xx=np.column_stack([x[tr],strength*segment[tr,None]*physical[tr]])
        experts=LogisticRegression(C=1,max_iter=500).fit(xx,y[tr])
        shared=experts.intercept_+z[va]@experts.coef_[0,:z.shape[1]]
        different=strength*physical[va]@experts.coef_[0,z.shape[1]:]
        # Compare cold-only, mixture gate, and a stable posterior excess over baseline prevalence.
        for pi in [0*gatep,gatep,np.clip((gatep-prior)/(1-prior),0,1)]:
            prob=(1-pi)*expit(shared)+pi*expit(shared+different)
            predictions.append(np.log(prob/(1-prob)))
    return np.column_stack(predictions)
models=['base','cold10','gate10','excess10','cold40','gate40','excess40']
def run():
    age=a.storage_days>=10;cold=(a.temperature<=6)&age
    slices={'cold':cold,'very_cold':cold&(a.temperature<=4),'older_cold':cold&(a.storage_days>45),'younger_cold':cold&(a.storage_days<=45),'mixed':age}
    splits={'seed_2011':StratifiedKFold(5,shuffle=True,random_state=2011).split(a,y),'day':GroupKFold(5).split(a,y,a.storage_days),'new_seed':StratifiedKFold(5,shuffle=True,random_state=44009).split(a,y)}
    res={}
    for split,folds in splits.items():
        p=np.zeros((len(a),len(models)))
        for tr,va in folds:p[va]=fit(tr,va)
        res[split]={name:{model:evaluate(y[ix],p[ix,0],p[ix,j],weights(ix)) for j,model in enumerate(models)} for name,ix in slices.items()}
        print(split,{k:round(v['delta'],5) for k,v in res[split]['cold'].items()},flush=True)
    (here/'2.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':run()

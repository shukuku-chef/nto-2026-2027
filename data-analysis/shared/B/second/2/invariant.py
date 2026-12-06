"""Estimate conditional temperature response on the line and audit counterfactual scan shifts."""
import os,sys,json
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='2'
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold,StratifiedKFold,KFold
from scipy.special import digamma
d=Path(__file__).resolve().parent
sys.path.insert(0,str(d.parents[1]/'local_max'))
from apples import refine,a,b,y,evaluate,weights

def controls(df):
    v=pd.get_dummies(df.variety).reindex(columns=sorted(a.variety.unique()),fill_value=0).to_numpy()
    return np.column_stack([df.storage_days,df.mass_g,df.diameter_mm,df.firmness,df.brix,df.red_share,np.log1p(df.spots),v])
def thermal_features(c,t,center,scale):
    z=(c-center)/scale
    # Conditional scanner response varies with physical maturity and visible damage.
    maturity=-.6*z[:,3]+.25*z[:,4]+.15*z[:,6]
    basis=np.column_stack([np.ones(len(z)),np.clip(maturity,-3,3),z[:,6].clip(-3,3),z[:,0].clip(-3,3)])
    # Linear ramp and an extra hot-range segment. Both are anchored to zero at 4 degrees.
    return np.column_stack([(t-4)[:,None]*basis,np.maximum(t-12,0)[:,None]*basis*.6])
def calibration(fit,held,base_slope):
    c=controls(fit);cv=controls(held)
    t=fit.temperature.to_numpy();tv=held.temperature.to_numpy()
    l=np.log(fit.ethylene.to_numpy())
    center=c.mean(0);scale=np.maximum(c.std(0),.5)
    z=(c-center)/scale;zv=(cv-center)/scale
    def nuisance(z):
        f=z[:,:7].clip(-4,4);j,k=np.tril_indices(7)
        return np.column_stack([z,.35*f[:,j]*f[:,k]])
    design=nuisance(z);valid=nuisance(zv)
    dose=thermal_features(c,t,center,scale)
    target=thermal_features(cv,tv,center,scale)
    # Orthogonalize both the thermal regressors and gas measurement against stable controls.
    resid=dose-Ridge(alpha=15).fit(design,dose).predict(design)
    gas=l-base_slope*(t-4)
    bio=Ridge(alpha=15).fit(design,gas)
    diff=gas-bio.predict(design)
    reg=Ridge(alpha=2800,fit_intercept=False).fit(resid,diff)
    corr=base_slope*(tv-4)+target@reg.coef_
    predicted=bio.predict(valid)+base_slope*(tv-4)+(target-Ridge(alpha=15).fit(design,dose).predict(valid))@reg.coef_
    return corr,predicted,bio.predict(valid)+base_slope*(tv-4)
def neutral(df,s,corrected):
    x=pd.get_dummies(df.drop(columns=['id','spoiled'],errors='ignore'),dtype=float)
    x.pop('ethylene');x.pop('temperature');x['log_spots']=np.log1p(x.spots);x['log_gas']=corrected;x['warm']=0.
    z=s['scale'].transform(x.reindex(columns=s['columns'],fill_value=0))
    mean=s['poisson'].predict(np.delete(z,[6,-3,-1],axis=1)).clip(.04,100.)
    rate=1+s['shape']/mean;alpha=s['shape']+df.spots.to_numpy()
    latent=np.column_stack([alpha/rate,digamma(alpha)-np.log(rate)])
    return np.column_stack([z,.5*s['count_scaler'].transform(latent)])
def corrections(target,s,seed):
    # Calibration uses only covariates of other line apples, excluding the row being corrected.
    cf=np.zeros(len(target));rm=np.zeros((len(target),2))
    for tr,va in KFold(4,shuffle=True,random_state=seed).split(target):
        cf[va],p0,p1=calibration(target.iloc[tr],target.iloc[va],s['slope'])
        rm[va]=np.column_stack([p1,p0])
    return cf,rm
def run():
    eligible=a.storage_days>=10;cold=(a.temperature<=6)&eligible
    mechanisms=['no_response','constant018','conditional','nonlinear','mixed_conditional']
    scores={}
    for seed,folds in [('by_day',GroupKFold(5).split(a,y,a.storage_days)),
                      ('fresh',StratifiedKFold(5,shuffle=True,random_state=16411).split(a,y))]:
        predictions={k:np.full((len(y),2),np.nan) for k in mechanisms}
        for j,(tr,va) in enumerate(folds):
            state={};x,_,_,_=refine.design(tr,state)
            lr=LogisticRegression(C=1,max_iter=500).fit(x[tr],y[tr])
            for mode in mechanisms:
                ids=va[eligible.to_numpy()[va] if mode.startswith('mixed') else cold.to_numpy()[va]]
                dval=a.iloc[ids].copy()
                rng=np.random.default_rng(202612+j)
                t0=dval.temperature.to_numpy();t1=rng.choice(b.temperature,len(dval))
                maturity=np.clip((6.8-dval.firmness.to_numpy())/1.3,-2,2)
                if mode=='no_response':effect=np.zeros(len(dval))
                elif mode=='constant018':effect=.018*(t1-t0)
                elif mode=='nonlinear':effect=.012*(t1-t0)+.025*(np.maximum(t1-12,0)-np.maximum(t0-12,0))
                else:effect=(.018+.016*maturity)*(t1-t0)
                dval['ethylene']=dval.ethylene*np.exp(effect)
                dval['temperature']=t1
                adj,_=corrections(dval,state,994+j)
                base=state['slope']*(t1-4);lg=np.log(dval.ethylene.to_numpy())
                for k,delta in enumerate([base,adj]):
                    predictions[mode][ids,k]=lr.decision_function(neutral(dval,state,lg-delta))
        report={}
        for name,p in predictions.items():
            use=np.isfinite(p[:,0]);report[name]=evaluate(y[use],p[use,0],p[use,1],weights(use))
        scores[seed]=report;print(seed,{k:round(v['delta'],5) for k,v in report.items()},flush=True)
    state={};refine.design(np.arange(len(y)),state)
    adj,r=corrections(b,state,99021);actual=np.log(b.ethylene.to_numpy())
    scores['real_line_unlabelled']={'rmse_old':float(np.sqrt(np.mean((actual-r[:,0])**2))),'rmse_conditional':float(np.sqrt(np.mean((actual-r[:,1])**2))),'median_abs_change_log_gas':float(np.median(abs(adj-state['slope']*(b.temperature.to_numpy()-4))))}
    (d/'metrics.json').write_text(json.dumps(scores,indent=2))
if __name__=='__main__':run()

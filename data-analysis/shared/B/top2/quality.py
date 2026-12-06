"""Hierarchical experts gated by unsupervised maturity and independent damage signals."""
from storage_profiles import *
from sklearn.mixture import GaussianMixture
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def quality(tr,va,state=None):
    x,z,_,_=refine.design(tr,state)
    base=LogisticRegression(C=1,max_iter=500).fit(x[tr],y[tr])
    ref=base.decision_function(z[va])
    # Residualize measurements against variety and age before learning physiological profiles.
    cov=np.column_stack([np.ones(len(z)),z[:,0],z[:,7:11]])
    w=z[:,[3,4,5,6,-4,-2,-1]]
    reg=Ridge(alpha=2).fit(cov[tr],w[tr])
    res=w-reg.predict(cov)
    scaler=StandardScaler().fit(res[tr]);res=scaler.transform(res).clip(-5,5)
    gate=GaussianMixture(n_components=3,covariance_type='full',reg_covar=.12,random_state=2026,n_init=3).fit(res[tr])
    prob=gate.predict_proba(res)
    # Cluster-specific deviations in intercept and slopes, shrunk toward the original model.
    dev=prob-prob[tr].mean(0)
    extra=np.einsum('ij,ik->ijk',dev,np.column_stack([np.ones(len(z)),res])).reshape(len(z),-1)
    predictions=[ref]
    for strength in [.025,.10,.25]:
        xx=np.column_stack([x,strength*extra]);zz=np.column_stack([z,strength*extra])
        m=LogisticRegression(C=1,max_iter=500).fit(xx[tr],y[tr])
        predictions.append(m.decision_function(zz[va]))
        if state is not None and strength==.10:
            state.update(reg=reg,rescaler=scaler,gate=gate,center=prob[tr].mean(0),expert=m,strength=strength)
    return np.column_stack(predictions)
if __name__=='__main__':
    age=a.storage_days>=10;cold=(a.temperature<=6)&age
    slices={'cold':cold,'very_cold':cold&(a.temperature<=4),'older_cold':cold&(a.storage_days>45),'younger_cold':cold&(a.storage_days<=45),'mixed':age}
    splits={'seed_2011':StratifiedKFold(5,shuffle=True,random_state=2011).split(a,y),'day':GroupKFold(5).split(a,y,a.storage_days),'new_seed':StratifiedKFold(5,shuffle=True,random_state=44009).split(a,y)}
    report={}
    for split,folds in splits.items():
        p=np.zeros((len(a),4))
        for tr,va in folds:p[va]=quality(tr,va)
        report[split]={name:{model:evaluate(y[ix],p[ix,0],p[ix,j],weights(ix)) for j,model in enumerate(['base','shrink025','shrink10','shrink25'])} for name,ix in slices.items()}
        print(split,{k:round(v['delta'],5) for k,v in report[split]['cold'].items()},flush=True)
    (here/'2_quality.json').write_text(json.dumps(report,indent=2))

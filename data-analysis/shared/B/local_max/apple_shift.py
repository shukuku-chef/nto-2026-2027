"""Audit a covariate-density adjustment and nonlinear tail compression."""
from apples import *
from sklearn.preprocessing import StandardScaler
def fit(tr,va):
    x,z,_,_=refine.design(tr)
    base=LogisticRegression(C=1,max_iter=500).fit(x[tr],y[tr])
    # Domain classifier sees stable, heat-neutralized measurements. No fruit outcome enters it.
    domain=np.vstack([z[tr],z[len(y):]])
    flag=np.r_[np.zeros(len(tr)),np.ones(len(b))]
    domain_fit=LogisticRegression(C=.3,max_iter=500).fit(domain,flag)
    odds=np.exp(domain_fit.decision_function(z[tr])).clip(.25,4)
    w=np.sqrt(odds/np.mean(odds))
    shifted=LogisticRegression(C=1,max_iter=500).fit(x[tr],y[tr],sample_weight=w)
    # Bound influence of extreme standardized continuous measurements, preserving local linear slopes.
    measured=[1,2,3,4,5,6,-4,-2,-1]
    clipped_x=x.copy();clipped_z=z.copy()
    for col in measured:
        lo,hi=np.quantile(x[tr,col],[.015,.985])
        clipped_x[:,col]=x[:,col].clip(lo,hi)
        clipped_z[:,col]=z[:,col].clip(lo,hi)
    robust=LogisticRegression(C=1,max_iter=500).fit(clipped_x[tr],y[tr])
    old=base.decision_function(z[va])
    return np.column_stack([old,.5*(old+shifted.decision_function(z[va])),.5*(old+robust.decision_function(clipped_z[va]))])
if __name__=='__main__':
    age=a.storage_days>=10;cold=(a.temperature<=6)&age
    slices={'cold':cold,'very_cold':cold&(a.temperature<=4),'older_cold':cold&(a.storage_days>45),'younger_cold':cold&(a.storage_days<=45),'mixed':age}
    splits={'seed_2011':StratifiedKFold(5,shuffle=True,random_state=2011).split(a,y),
            'day':GroupKFold(5).split(a,y,a.storage_days),'new_seed':StratifiedKFold(5,shuffle=True,random_state=29117).split(a,y)}
    report={}
    for split,folds in splits.items():
        p=np.zeros((len(a),3))
        for tr,va in folds:
            p[va]=fit(tr,va)
        report[split]={name:{model:evaluate(y[ix],p[ix,0],p[ix,j],weights(ix)) for j,model in [(1,'shift'),(2,'tails')]} for name,ix in slices.items()}
    (here/'2_shift.json').write_text(json.dumps(report,indent=2))
    print({k:{m:round(r['delta'],5) for m,r in s['cold'].items()} for k,s in report.items()})

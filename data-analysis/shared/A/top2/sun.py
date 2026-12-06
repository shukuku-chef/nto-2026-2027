from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.special import ndtr
from sklearn.model_selection import GroupKFold
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent/'1'))
from physical import train,test,sample,factors,alternative,estimate
def forward(x,p,name):
    day,h,c,t,k,s=x
    gamma=2*np.pi*(day-p[0])/365
    dec=p[2]*np.cos(gamma)
    if 'season' in name:dec+=p[14]*np.cos(2*gamma)+p[15]*np.sin(2*gamma)
    alt=np.maximum(0,np.sin(np.deg2rad(56))*np.sin(dec)+np.cos(np.deg2rad(56))*np.cos(dec)*np.cos((h-p[1])*np.pi/12))
    sun=alt**p[3]
    if 'air' in name:sun*=np.exp(-p[16]*(1/(alt+.12)-1))
    cloud=1-p[4]*c**p[5]
    if 'cloud' in name:cloud+=p[17]*c*(1-c)*(c-.5)
    return k*sun*cloud*(1+p[6]*(t-15))*p[7:13][s]+p[13]
def run(tr,va,name,save=False):
    x=factors(tr);v=factors(va)
    y=tr.energy_kwh.to_numpy()
    p=np.r_[172,12,.409,1.1,.75,1.6,-.003,np.full(6,.8),0.,0.,0.,0.,0.]
    lo=np.r_[166,11.8,.38,.85,.66,1.1,-.01,np.full(6,.55),-.03,-.02,-.02,-.01,-.5]
    hi=np.r_[178,12.2,.45,1.4,.85,2.1,.005,np.full(6,1.1),.03,.02,.02,.02,.5]
    active=list(range(14))+([14,15] if 'season' in name else [])+([16] if 'air' in name else [])+([17] if 'cloud' in name else [])
    ref=p.copy()
    sigma0=.025; frac=.06
    for _ in range(4):
        mu=forward(x,p,name)
        sigma=np.sqrt(sigma0**2+(frac*np.maximum(0,mu))**2)
        def residual(q):
            full=ref.copy();full[active]=q
            m=forward(x,full,name)
            r=(y-m)/sigma
            zero=y==0
            # One-sided measurement likelihood for readings at the sensor floor.
            r[zero]=-np.sqrt(-2*np.log(np.maximum(ndtr((.0005-m[zero])/sigma[zero]),1e-30)))
            return np.r_[r,(full[0]-172)/4,(full[1]-12)/.12,(full[2]-.409)/.02,full[14:16]/.01,full[16]/.01,full[17]/.3]
        p[active]=least_squares(residual,p[active],bounds=(lo[active],hi[active]),loss='soft_l1',f_scale=2,max_nfev=80).x
        mu=forward(x,p,name)
        dark=mu<.02;daylight=mu>1
        pos=dark&(y>.0005)
        if pos.sum()>8:sigma0=np.clip(np.median(y[pos])/0.675,.008,.035)
        frac=np.clip(np.median(abs(y[daylight]-mu[daylight])/mu[daylight])/0.675,.025,.11)
    if save:return p
    return np.maximum(0,forward(v,p,name))
if __name__=='__main__':
    out=[]
    for group,splits in [('main',GroupKFold(5).split(train,groups=train.date)),('quarter',GroupKFold(4).split(train,groups=pd.to_datetime(train.date).dt.quarter))]:
        for i,(a,b) in enumerate(splits):
            tr,va=train.iloc[a],train.iloc[b]
            for name in ['submitted','A_1_v3','censored','censored air','censored season','censored cloud']:
                p=estimate(tr,va,'sun') if name=='submitted' else alternative(tr,va,'lat') if name=='A_1_v3' else run(tr,va,name)
                out.append(dict(group=group,fold=i,name=name,mae=abs(p-va.energy_kwh).mean(),dark_mae=abs(p[va.energy_kwh<=.03]-va.energy_kwh[va.energy_kwh<=.03]).mean()))
    d=pd.DataFrame(out);d.to_csv(folder/'sun_folds.csv',index=False);print(d.groupby(['group','name']).mae.mean())

from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from report import ROOT, publish
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold

data=ROOT/'data/1'
train,test,sample=[pd.read_csv(data/f'{f}.csv') for f in ('train','test','sample_submission')]
def factors(df):
    day=pd.to_datetime(df.date).dt.dayofyear.to_numpy()
    return day, df.hour.to_numpy(),df.cloud_cover.to_numpy()/100, df.temp_c.to_numpy(),df.capacity_kw.to_numpy(),df.site_id.str[1:].astype(int).to_numpy()-1
def estimate(tr,va,method):
    y=tr.energy_kwh.to_numpy()
    if method=='Деревья':
        def features(df):
            day,h,c,t,k,s=factors(df)
            return np.c_[np.cos(2*np.pi*(day-172)/365),h,c,t,s]
        model=ExtraTreesRegressor(n_estimators=120,min_samples_leaf=2,n_jobs=2,random_state=51).fit(features(tr),y/tr.capacity_kw)
        return model.predict(features(va))*va.capacity_kw
    def forward(df,p):
        day,h,c,t,k,s=factors(df)
        season=np.cos(2*np.pi*(day-p[0])/365)
        ang=(h-p[1])*np.pi/12
        dec=p[2]*season
        lat=p[3]
        sun=np.maximum(0,np.sin(lat)*np.sin(dec)+np.cos(lat)*np.cos(dec)*np.cos(ang))
        return k*sun**p[4]*(1-p[5]*c**p[6])*(1+p[7]*(t-15))*p[8:][s]
    p=np.r_[172,12,.41,.97,1,.75,1,0,np.ones(6)]
    low=np.r_[150,10,.2,.6,.5,.2,.4,-.02,np.full(6,.5)]
    high=np.r_[190,14,.65,1.3,2.5,1,4,.02,np.full(6,2.)]
    fit=least_squares(lambda q:forward(tr,q)-y,p,bounds=(low,high),loss='soft_l1',f_scale=.10)
    return forward(va,fit.x)

if __name__=='__main__':
    methods={m:[] for m in ('Деревья','Солнечная высота и облачность')}
    for a,b in GroupKFold(5).split(train,groups=train.date):
        for m in methods:
            pred=estimate(train.iloc[a],train.iloc[b],m)
            methods[m].append(np.mean(abs(pred-train.iloc[b].energy_kwh)))
    best=min(methods,key=lambda m:np.mean(methods[m]))
    assert sample.id.equals(test.id)
    publish(1,sample,estimate(train,test,best),'MAE, кВт·ч','Пять фолдов GroupKFold с группировкой по дате',methods,'Модель оценивает сезонное склонение, час максимума, погодную поправку и коэффициенты шести школ по обучающим наблюдениям.',best)

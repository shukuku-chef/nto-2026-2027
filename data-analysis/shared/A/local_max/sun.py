from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent/'1'))
from physical import train,alternative
from fitted_predict import infer

def features(d,base,mode):
    f=np.c_[d.wind_ms/4-1,np.maximum(d.temp_c.to_numpy()-20,0)/10,(d.cloud_cover.to_numpy()/100-.5)**2]
    if mode=='час школы':
        f=(pd.get_dummies(d.site_id).reindex(columns=[f'S{i:02d}' for i in range(1,7)],fill_value=0).to_numpy() * ((d.hour.to_numpy()-12)/5)[:,None])
    return f*base[:,None]

if __name__=='__main__':
    group=train.date
    stress=pd.to_datetime(train.date).dt.quarter
    out=[]
    for name,splits in [('main',GroupKFold(5).split(train,groups=group)),('quarter',GroupKFold(4).split(train,groups=stress))]:
        for idx,(a,b) in enumerate(splits):
            tr,va=train.iloc[a],train.iloc[b];state={}
            base=alternative(tr,va,'lat',state)
            fit=infer(1,tr,state)
            for mode in ['A_1_v3','погода','час школы']:
                p=base.copy()
                if mode!='A_1_v3':
                    x=features(tr,fit,mode)
                    reg=Ridge(alpha=15,fit_intercept=False).fit(x,tr.energy_kwh-fit,sample_weight=1/(.12+fit)**2)
                    p=np.maximum(0,p+reg.predict(features(va,base,mode)))
                out.append(dict(window=name,fold=idx,method=mode,mae=np.mean(abs(va.energy_kwh-p))))
    d=pd.DataFrame(out);d.to_csv(folder/'sun.csv',index=False);print(d.groupby(['window','method']).mae.mean())

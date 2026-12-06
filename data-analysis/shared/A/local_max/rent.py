from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'4'))
from cold_start import train,test,sample,fit,apply,identity
folder=Path(__file__).resolve().parent

def alt(tr,va,state,kind):
    past=tr.copy()
    past['unit']=pd.MultiIndex.from_frame(past[identity]).to_flat_index()
    past['y']=np.log(past.price)
    mean=past.groupby('unit')[['month','y']].transform('mean')
    t=past.month-mean.month
    residual=past.y-mean.y-state['slope']*t
    district=kind.startswith('район')
    keys=past.district if district else past.unit
    cov=(t*residual).groupby(keys).sum()
    square=t.pow(2).groupby(keys).sum()
    shrink=4000 if district else 200
    slopes=cov/(square+shrink)
    key=pd.Series(pd.MultiIndex.from_frame(va[identity]).to_flat_index(),index=va.index)
    last_time=past.groupby('unit').month.mean()
    past_slope=va.district.map(slopes) if district else key.map(slopes)
    # Corrections apply only where a past apartment baseline has actually been observed.
    previous=key.map(state['levels'])
    old=apply(va,state)
    new_log=previous+state['slope']*va.month+past_slope.fillna(0)*(va.month-key.map(last_time))
    if kind=='район и квартира':
        rr=residual-t*past.district.map(slopes)
        den=(t*t).groupby(past.unit).sum()
        local=(t*rr).groupby(past.unit).sum()/(den+200)
        new_log+=key.map(local).fillna(0)*(va.month-key.map(last_time))
    return np.where(previous.notna(),np.round(np.exp(new_log)/500)*500,old)
if __name__=='__main__':
    records=[]
    for group,windows in [('main',[(6,6),(9,6),(12,6)]),('late',[(15,3)]),('early',[(3,3)]),('stress',[(4,3),(7,3),(10,3),(13,3),(16,2)])]:
        for month,h in windows:
            tr=train[train.month<=month];va=train[train.month.between(month+1,month+h)]
            state=fit(tr,'ridge=25')
            for name in ['A_4_v3','район','квартира','район и квартира']:
                p=apply(va,state) if name=='A_4_v3' else alt(tr,va,state,name)
                records.append(dict(window=group,month=month,h=h,method=name,mape=float(np.mean(abs(p/va.price-1)))))
    df=pd.DataFrame(records);df.to_csv(folder/'rent.csv',index=False)
    print(df.groupby(['window','method']).mape.mean().round(7))

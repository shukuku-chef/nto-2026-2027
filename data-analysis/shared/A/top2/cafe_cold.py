"""Leave shops out entirely to evaluate a new opening. Shop IDs are categorical keys."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[2]/'work/B/7'))
from stress import fixed_pair
from forecast import daily,annotate,rows,shops,totals,wape
def cold(tr,va,mode):
    d=tr[tr.open].merge(totals,on=['date','shop_id'])
    week=d.groupby('weekend').n.mean()
    ratio=week[True]/week[False]
    d['exposure']=np.where(d.weekend,ratio,1.)
    tab=d.groupby('shop_id').agg(n=('n','sum'),exposure=('exposure','sum'))
    demand=tab.n/tab.exposure
    s=shops.loc[demand.index]
    # Historical revenue per order, already incorporates the fraction paid.
    city_ticket=d.groupby('city').revenue.sum()/d.groupby('city').n.sum()
    if mode=='elastic':
        x=np.log(s.seats.to_numpy())[:,None]
        reg=Ridge(alpha=1.5).fit(x,np.log(demand),sample_weight=tab.exposure/(tab.exposure+4))
        resid=np.log(demand)-reg.predict(x)
        bycity=resid.groupby(s.city).agg(['sum','size'])
        correction=bycity['sum']/(bycity['size']+4)
        coldflow=np.exp(reg.predict(np.log(va.seats.to_numpy())[:,None])+va.city.map(correction).fillna(0))
    else:
        z=np.log(s.seats.to_numpy()[None,:]/va.seats.to_numpy()[:,None])
        nearby=(va.city.to_numpy()[:,None]==s.city.to_numpy()[None,:]).astype(float)
        weights=np.exp(-z*z/(2*.31**2))*(1+1.5*nearby)
        elasticity=.70
        flows=demand.to_numpy()[None,:]*np.exp(-elasticity*z)
        coldflow=(weights*flows).sum(1)/weights.sum(1)
    return np.where(va.open,coldflow*np.where(va.weekend,ratio,1.)*va.city.map(city_ticket)*.989,0)
def trial():
    records=[]
    for group,ds,h in [('month','2026-08-30',31),('late','2026-09-16',14)]:
        end=pd.Timestamp(ds);tr=daily(rows[rows.date<=end]);va=daily(rows[(rows.date>end)&(rows.date<=end+pd.Timedelta(days=h))])
        established=tr[tr.open].groupby('shop_id').size(); ids=established[established>=7].index
        for shop in ids:
            a=tr[tr.shop_id!=shop];b=va[va.shop_id==shop]
            base=fixed_pair(a,b,end)[1]
            for mode in ['B_7_v1','elastic','neighbors']:
                p=base if mode=='B_7_v1' else cold(a,b,mode)
                records.append(dict(window=group,shop=shop,city=shops.at[shop,'city'],seats=shops.at[shop,'seats'],mode=mode,abs=np.abs(p-b.revenue).sum(),den=b.revenue.sum()))
    df=pd.DataFrame(records);df.to_csv(folder/'cafe_cold.csv',index=False)
    for name,q in [('all',df),('Tula',df[df.city=='Тула']),('large',df[df.seats>=45])]:
        z=q.groupby(['window','mode'])[['abs','den']].sum();print(name,(z['abs']/z.den).round(5).to_dict())
if __name__=='__main__':trial()

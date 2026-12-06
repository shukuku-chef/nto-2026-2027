"""Forecast traffic using historical local sales and partially pooled store rates."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[key]='2'
import json
import sys
sys.dont_write_bytecode=True
from pathlib import Path
from dataclasses import asdict,dataclass,replace
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

here=Path(__file__).resolve().parent
root=here.parents[2]
sys.path.insert(0,str(root/'work/A/7'))
from deeper import rows,daily,annotate,shops,sample,test,totals,predict as volume,candidate

@dataclass(frozen=True)
class Settings:
    shrink_days:float=1.5
    ticket_pool:float=10000
    pay_pool:float=10000
    median:float=1.0
    weekend_days:float=400.
    weekday:float=0.
    city_weekday:float=0.
    recency:float=0.
    trend:float=0.
    shrink_city:float=.35

def reference(tr,va):
    return ((candidate(tr,va,'shrink local')+candidate(tr,va,'local median'))/2+volume(tr,va,'Число заказов и чек'))/2

def train_model(tr,cutoff,st):
    df=tr[tr.open].merge(totals,on=['shop_id','date'],validate='one_to_one')
    days=(cutoff-df.date).dt.days
    df['w']=np.exp(-st.recency*days)
    df['dow']=df.date.dt.weekday
    # Iterate weekday and store levels so entries due to new openings don't distort the calendar.
    mult=1.25
    for _ in range(3):
        exposure=pd.Series(np.where(df.weekend,mult,1),index=df.index)
        raw=df.groupby('shop_id').n.sum()/exposure.groupby(df.shop_id).sum()
        residual=df.n/df.shop_id.map(raw)
        effects=residual.groupby(df.weekend).mean()
        mult=effects[True]/effects[False]
    weekend=np.where(df.weekend,mult,1.)
    days_eff=(df.w*weekend).groupby(df.shop_id).sum()
    hist=(df.w*df.n).groupby(df.shop_id).sum()/days_eff
    known=shops.join(hist.rename('traffic')).dropna(subset='traffic')
    seats=known[['seats']]
    reg=Ridge(alpha=1).fit(seats,known.traffic,sample_weight=days_eff.loc[known.index]/(days_eff.loc[known.index]+3))
    prior=pd.Series(reg.predict(shops[['seats']]),index=shops.index)
    city_offset=(known.traffic-prior.loc[known.index]).groupby(known.city).mean()
    prior+=st.shrink_city*shops.city.map(city_offset).fillna(0)
    flow=(hist*days_eff+st.shrink_days*prior)/(days_eff+st.shrink_days)
    flow=flow.fillna(prior)
    # Estimate residual calendar effects with strong partial pooling.
    rel=df.n/(df.shop_id.map(flow)*weekend)
    local_week=(df[df.weekend].groupby('shop_id').n.sum()+st.weekend_days*flow*mult)/(df[df.weekend].groupby('shop_id').size()+st.weekend_days)
    local_week=(local_week/(flow*mult)).fillna(1)
    share=df.weekend.groupby(df.shop_id).mean().reindex(shops.index).fillna(2/7)
    # Shrink the average basket to the city; unit prices differ by city.
    past=rows[(rows.date<=cutoff)&rows.shop_id.isin(df.shop_id.unique())].copy()
    prices=past.groupby(['city','sku']).unit_price.transform('median')
    past['sales']=past.qty*past.unit_price.fillna(prices)
    tickets=past.groupby(['shop_id','order_id']).sales.sum().reset_index()
    tickets['city']=tickets.shop_id.map(shops.city)
    counts=df.groupby('shop_id')[['paid','n']].sum()
    ticket_city=shops.city.map(tickets.groupby('city').sales.mean())
    ticket_shop=(tickets.groupby('shop_id').sales.sum()+st.ticket_pool*ticket_city)/(counts.paid+st.ticket_pool)
    ticket_shop=ticket_shop.fillna(ticket_city)
    global_paid=counts.paid.sum()/counts.n.sum()
    rate=((counts.paid+st.pay_pool*global_paid)/(counts.n+st.pay_pool)).reindex(shops.index).fillna(global_paid)
    # First-order mean-minus-median for a compound Poisson sum of paid checks.
    # Third cumulant / (6 * second cumulant) is expressed in rubles.
    third=tickets.sales.pow(3).groupby(tickets.city).mean()
    second=tickets.sales.pow(2).groupby(tickets.city).mean()
    correction=shops.city.map(third/(6*second))
    ratio=(rel.groupby(df.dow).mean()/rel.groupby(df.weekend).mean().reindex([False]*5+[True]*2).to_numpy()).to_dict()
    cityday=rel.groupby([df.city,df.dow]).mean()
    cityweek=rel.groupby([df.city,df.weekend]).mean()
    last=df.date.max()
    midpoint=last-(last-df.date.min())/2
    raw_rel=df.n/(df.shop_id.map(flow)*weekend)
    change=raw_rel[df.date>midpoint].mean()/raw_rel[df.date<=midpoint].mean()
    model={}
    for id in shops.index:
        p=[]
        for dow in range(7):
            isweek=dow>=5
            c=shops.at[id,'city']
            loc=1+(local_week[id]-1)*(float(isweek)-share[id])
            city_res=cityday.get((c,dow),1)/cityweek.get((c,isweek),1)
            forecast=flow[id]*(mult if isweek else 1)*loc*(ratio[dow]**st.weekday)*(city_res**st.city_weekday)
            p.append(float(forecast*change**st.trend*rate[id]*ticket_shop[id]-st.median*correction[id]))
        model[id]=p
    return model

def apply(model,frame):
    return np.array([model[s][d.weekday()] if o else 0. for s,d,o in zip(frame.shop_id,frame.date,frame.open)])
def wape(y,p):
    return float(np.abs(y-p).sum()/y.sum())
windows=[('2026-09-02',14),('2026-09-09',14),('2026-09-16',14),('2026-08-30',31),('2026-09-20',10)]
settings=Settings()
variants={'base':settings,'mean':replace(settings,median=0),'pay_ticket_full_pool':replace(settings,pay_pool=1e8,ticket_pool=1e8),
          'ticket_local':replace(settings,ticket_pool=400),'weekend_local':replace(settings,weekend_days=12),
          'more_shrink_new':replace(settings,shrink_days=7),'daily':replace(settings,weekday=.35),
          'city_calendar':replace(settings,city_weekday=.25),'recency':replace(settings,recency=.035),
          'trend':replace(settings,trend=.4),'strong_median':replace(settings,median=1.5)}
if __name__=='__main__':
    result={k:[] for k in ['A_7_v3',*variants]}
    for ds,length in windows:
        end=pd.Timestamp(ds)
        tr=daily(rows[rows.date<=end])
        va=daily(rows[(rows.date>end)&(rows.date<=end+pd.Timedelta(days=length))])
        result['A_7_v3'].append(wape(va.revenue,reference(tr,va)))
        for name,st in variants.items():
            p=apply(train_model(tr,end,st),va)
            result[name].append(wape(va.revenue,p))
    for name,s in result.items():print(name,np.round(s,6))
    (here/'cv.json').write_text(json.dumps(result,indent=2))

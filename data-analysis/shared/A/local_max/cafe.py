from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
folder=Path(__file__).resolve().parent
root=folder.parents[2]
sys.path.insert(0,str(root/'work/B/7'))
from stress import fixed_pair
from forecast import daily,annotate,rows,shops,totals,wape

def predict(tr,va,cutoff,mode):
    hist=tr[tr.open].merge(totals,on=['date','shop_id'])
    p=rows[rows.date<=cutoff].copy()
    prices=p.groupby(['city','sku']).unit_price.median().unstack()
    day=hist.date.dt.weekday
    flow_week=hist.groupby('weekend').n.mean()
    w=flow_week[True]/flow_week[False]
    hist['exposure']=np.where(hist.weekend,w,1.)
    tab=hist.groupby('shop_id').agg(orders=('n','sum'),paid=('paid','sum'),exposure=('exposure','sum'))
    base=tab.orders/tab.exposure
    design=pd.get_dummies(shops[['seats','city']],columns=['city'],dtype=float)
    model=Ridge(alpha=5).fit(design.loc[base.index],base)
    prior=pd.Series(model.predict(design),index=shops.index)
    flow=((tab.orders+3*prior)/(tab.exposure+3)).fillna(prior)
    rate=tab.paid.sum()/tab.orders.sum()
    local_rate=((tab.paid+1200*rate)/(tab.orders+1200)).reindex(shops.index).fillna(rate)
    # Estimate quantity of each SKU per paid check. Reuse city price for valuation.
    sku=p.groupby(['shop_id','sku']).qty.sum().unstack(fill_value=0)
    city=sku.groupby(shops.city).sum()
    cpaid=tab.paid.groupby(shops.city).sum()
    global_mix=sku.sum()/tab.paid.sum()
    citymix=(city+np.outer(np.full(len(city),1500),global_mix))/(cpaid+1500).to_numpy()[:,None]
    pool=citymix.reindex(shops.city).set_axis(shops.index)
    q=(sku.reindex(shops.index).fillna(0)+pool*1000)/(tab.paid.reindex(shops.index).fillna(0)+1000).to_numpy()[:,None]
    if 'global' in mode:
        q=q*.25+.75*global_mix
    value=(q*prices.reindex(shops.city).set_axis(shops.index)).sum(axis=1)
    output=va.shop_id.map(flow*local_rate*value).to_numpy()*np.where(va.weekend,w,1)
    if 'weekday' in mode:
        p['weekend']=p.date.dt.weekday>=5
        sales=p.assign(sale=p.qty*p.unit_price.fillna(p.groupby(['city','sku']).unit_price.transform('median'))).groupby(['city','weekend']).sale.sum()
        adj=(sales/hist.groupby(['city','weekend']).paid.sum())/(sales.groupby('city').sum()/hist.groupby('city').paid.sum()).reindex(sales.index.get_level_values('city')).to_numpy()
        output*=np.array([adj[c,w] for c,w in zip(va.city,va.weekend)])**.4
    return np.where(va.open,output*.989,0)

if __name__=='__main__':
    records=[]
    main=[('2026-09-02',14),('2026-09-09',14),('2026-09-16',14)]
    extra=[('2026-08-30',31),('2026-09-20',10)]
    # Nonoverlapping validation weeks, no October values or competition scores.
    stress=[(str(dt.date()),7) for dt in pd.date_range('2026-08-26',periods=5,freq='7D')]
    for group,windows in [('main',main),('extra',extra),('early',[('2026-08-26',4)]),('stress',stress)]:
        for ds,h in windows:
            end=pd.Timestamp(ds);tr=daily(rows[rows.date<=end]);va=daily(rows[(rows.date>end)&(rows.date<=end+pd.Timedelta(days=h))])
            ref=fixed_pair(tr,va,end)[1]
            for name in ['B_7_v1','город','global','weekday','ансамбль']:
                p=ref if name=='B_7_v1' else predict(tr,va,end,name)
                if name=='ансамбль':p=.5*(ref+p)
                records.append(dict(window=group,date=ds,h=h,method=name,wape=wape(va.revenue,p)))
    df=pd.DataFrame(records);df.to_csv(folder/'cafe.csv',index=False)
    print(df.groupby(['window','method']).wape.mean().round(7))

"""Estimate conditional Bayes WAPE for a fitted compound-Poisson daily cash model."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
d=Path(__file__).resolve().parent
src=d.parents[3]/'data/7'
o=pd.read_csv(src/'orders.csv').drop_duplicates()
s=pd.read_csv(src/'shops.csv').set_index('shop_id')
o['s']=o.shop_id.fillna(o.terminal_id.map(s.reset_index().set_index('terminal_id').shop_id))
o['city']=o.s.map(s.city);o['day']=pd.to_datetime(o.created_at).dt.normalize()
o=o[o.status.str.strip().str.lower().eq('paid')].copy()
it=pd.read_csv(src/'order_items.csv').merge(o[['order_id','city']],on='order_id')
price=it.unit_price.fillna(it.groupby(['city','sku']).unit_price.transform('median'))
o['cash']=o.order_id.map((it.qty*price).groupby(it.order_id).sum())
assert o.cash.notna().all()
daily=o.groupby(['s','day']).size().rename('paid').reset_index()
daily['weekend']=daily.day.dt.dayofweek>=5
daily['month_check']=daily.day>pd.Timestamp('2026-08-30')
rng=np.random.default_rng(81464)
def draw(rate,basket,n):
    counts=rng.poisson(rate,n);idx=np.r_[0,np.cumsum(counts)]
    sums=np.r_[0,np.cumsum(rng.choice(basket,size=idx[-1],replace=True))]
    return np.diff(sums[idx])
def estimate(scope):
    totals=np.zeros(4);var=0.;nstrata=0
    for (store,weekend),h in daily.groupby(['s','weekend']):
        n=h.month_check.sum()
        if not n:continue
        mu=h.paid.mean()
        # Parameters are treated as known by the oracle in the fitted world, including the new shop.
        items=o.loc[o.s.eq(store) if scope=='shop' else o.city.eq(s.at[store,'city']),'cash'].to_numpy()
        oracle=np.median(draw(mu,items,6000))
        roll=draw(mu,items,12000)
        err=np.abs(roll-oracle)
        mean=mu*items.mean();std=np.sqrt(mu*np.mean(items**2))
        approx=np.sqrt(2/np.pi)*std
        totals+=n*np.array([err.mean(),approx,mean,np.abs(roll-mean).mean()])
        var+=n*n*err.var(ddof=1)/len(err);nstrata+=1
    return dict(n_strata=nstrata,open_shop_days=int(daily.month_check.sum()),ratio_mc=float(totals[0]/totals[2]),mc_standard_error=float(np.sqrt(var)/totals[2]),normal_approx=float(totals[1]/totals[2]),mean_rule=float(totals[3]/totals[2]))
out={k:estimate(k) for k in ['city','shop']}
(d/'conditional_wape.json').write_text(json.dumps(out,indent=2));print(out)

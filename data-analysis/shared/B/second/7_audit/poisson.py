"""Independent read-only model check for traffic: calendar, dispersion, and shared day shocks."""
from pathlib import Path
import numpy as np
import pandas as pd
import json
d=Path(__file__).resolve().parent
root=d.parents[3];src=root/'data/7'
orders=pd.read_csv(src/'orders.csv').drop_duplicates()
stores=pd.read_csv(src/'shops.csv')
shop=orders.shop_id.fillna(orders.terminal_id.map(stores.set_index('terminal_id').shop_id))
date=pd.to_datetime(orders.created_at).dt.normalize()
traffic=pd.crosstab(date,shop)
regular=stores[stores.opened_at<str(date.min().date())].set_index('shop_id')
traffic=traffic[regular.index]
x=traffic.to_numpy().T;weekend=(traffic.index.dayofweek>=5);city=regular.city.to_numpy()
def fit(x):
    means=np.stack([x[:,~weekend].mean(1),x[:,weekend].mean(1)],axis=1)
    return means[:,weekend.astype(int)]
def stat(x):
    mu=fit(x);r=(x-mu)/np.sqrt(mu)
    dispersion=np.square(r).sum()/(x.size-2*x.shape[0])
    city_shock=np.mean([np.mean(np.sum(r[city==c],0)**2)/(city==c).sum() for c in np.unique(city)])
    global_shock=np.mean(r.sum(0)**2)/x.shape[0]
    serial=np.mean(r[:,:-1]*r[:,1:])
    return np.array([dispersion,city_shock,global_shock,serial])
rng=np.random.default_rng(59137)
s=stat(x);mu=fit(x);null=np.array([stat(rng.poisson(mu)) for _ in range(2500)])
names=['dispersion','within_city_day_shock','network_day_shock','lag1_covariance']
out={k:{'observed':val,'null_interval':np.quantile(null[:,j],[.025,.975]).tolist(),'two_sided_p':min(1,2*min((1+(null[:,j]>=val).sum())/2501,(1+(null[:,j]<=val).sum())/2501))} for j,(k,val) in enumerate(zip(names,s))}
out.update(n_shops=x.shape[0],n_days=x.shape[1],order_count=int(x.sum()),note='parametric bootstrap tests a fixed per-store weekday/weekend Poisson null, refitted inside every simulation')
(d/'poisson.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

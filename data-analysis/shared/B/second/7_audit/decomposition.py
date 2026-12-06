"""Accounting decomposition of the Aug-30 forecast error. Realized factors are diagnostics only."""
import os,sys,json,itertools
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='2'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np
import pandas as pd
d=Path(__file__).resolve().parent
root=d.parents[3];src=root/'data/7'
sys.path.insert(0,str(root/'work/B/7'))
from stress import fixed_pair
from forecast import daily,rows
shops=pd.read_csv(src/'shops.csv').set_index('shop_id')
order=pd.read_csv(src/'orders.csv').drop_duplicates()
assert order.order_id.is_unique
order['idshop']=order.shop_id.fillna(order.terminal_id.map(shops.reset_index().set_index('terminal_id').shop_id))
order['city']=order.idshop.map(shops.city)
order['date']=pd.to_datetime(order.created_at).dt.normalize()
order['paid']=order.status.str.strip().str.lower().eq('paid')
end=pd.Timestamp('2026-08-30')
items=pd.read_csv(src/'order_items.csv')
joined=items.merge(order[['order_id','city','date','idshop','paid']],on='order_id',validate='many_to_one')
prices=joined[joined.date<=end].groupby(['city','sku']).unit_price.median()
joined['unit_price']=joined.unit_price.fillna(pd.Series(joined.set_index(['city','sku']).index.map(prices).to_numpy(),index=joined.index))
assert joined.unit_price.notna().all()
joined['cash']=joined.qty*joined.unit_price
tickets=joined.groupby('order_id').cash.sum()
order['cash']=order.order_id.map(tickets)
assert order.cash.notna().all()
order['earned']=order.paid*order.cash
hist=order[order.date<=end];future=order[order.date>end]
tr=daily(rows[rows.date<=end]);va=daily(rows[rows.date>end]);reference=fixed_pair(tr,va,end)[1]
va=va.assign(ref=reference).query('open').copy()
fact=future.groupby(['idshop','date']).agg(n=('paid','size'),paid=('paid','sum'),rev=('earned','sum'))
va=va.join(fact,on=['shop_id','date'],validate='one_to_one')
assert np.allclose(va.rev,va.revenue) and (va.paid>0).all()
# City-level ticket means / network payment rates; shop-level shrinkage uses only history up to Aug 30.
hf=hist.groupby('idshop').agg(n=('paid','size'),paid=('paid','sum'),earned=('earned','sum'))
city=hist.groupby('city').agg(paid=('paid','sum'),earned=('earned','sum'))
shop_pay=((hf.paid+800*hist.paid.mean())/(hf.n+800)).reindex(shops.index).fillna(hist.paid.mean())
city_basket=shops.city.map(city.earned/city.paid)
shop_basket=((hf.earned+400*city_basket)/(hf.paid+400)).fillna(city_basket)
p0=va.shop_id.map(shop_pay).to_numpy();b0=va.shop_id.map(shop_basket).to_numpy()
r0=va.ref.to_numpy();r=va.rev.to_numpy()
n0=r0/(p0*b0)
old=np.column_stack([n0,p0,b0]);new=np.column_stack([va.n,va.paid/va.n,va.rev/va.paid])
names=['traffic','pay','basket']
def wape(x):return np.abs(r-x).sum()/r.sum()
W={}
for i in range(4):
    for picked in itertools.combinations(range(3),i):
        x=old.copy();x[:,picked]=new[:,picked]
        W[picked]=wape(x.prod(1))
phi=np.zeros(3)
for perm in itertools.permutations(range(3)):
    selected=()
    for j in perm:
        added=tuple(sorted(selected+(j,)))
        phi[j]+=(W[selected]-W[added])/6;selected=added
va['e']=va.rev-va.ref;va['abs_e']=va.e.abs()
byday=va.groupby('date').agg(error=('abs_e','sum'),den=('rev','sum'),bias=('e','sum'))
weekly=(va.date-end).dt.days.sub(1)//7
week=va.groupby(weekly).agg(error=('abs_e','sum'),rev=('rev','sum'),bias=('e','sum'))
vs=va.set_index(['shop_id','date']).sort_index()
lag=vs[['e','rev','ref']].copy();lag.index=lag.index.set_levels([lag.index.levels[0],lag.index.levels[1]+pd.Timedelta(days=7)])
paired=vs[['e','rev','ref']].join(lag,lsuffix='_now',rsuffix='_week').dropna()
revenue=paired.rev_now
out=dict(cutoff=str(end.date()),days=va.date.nunique(),open_shop_days=len(va),wape=float(wape(r0)),
         hindsight_wape={'+'.join(names[j] for j in k) or 'reference':float(v) for k,v in W.items()},
         shapley_contribution=dict(zip(names,phi)),mean_abs_error_rub=float(va.abs_e.mean()),median_abs_error_rub=float(va.abs_e.median()),
         daily_error_quantiles=np.quantile(byday.error/byday.den,[.1,.5,.9]).tolist(),
         bias_over_total=float(va.e.sum()/r.sum()),week_wape=(week.error/week.rev).tolist(),
         lag7_residual_corr=float(paired.e_now.corr(paired.e_week)),lag7_raw_wape=float(abs(revenue-paired.rev_week).sum()/revenue.sum()),
         baseline_same_lag_subset_wape=float(abs(revenue-paired.ref_now).sum()/revenue.sum()))
(d/'decomposition.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

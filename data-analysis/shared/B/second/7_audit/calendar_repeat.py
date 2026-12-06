"""Does a shared weekday profile from weeks 1–3 repeat across weeks 4–6?"""
from pathlib import Path
import itertools,json
import numpy as np
import pandas as pd
d=Path(__file__).resolve().parent
src=d.parents[3]/'data/7'
o=pd.read_csv(src/'orders.csv').drop_duplicates()
shop=pd.read_csv(src/'shops.csv').set_index('shop_id')
o['s']=o.shop_id.fillna(o.terminal_id.map(shop.reset_index().set_index('terminal_id').shop_id))
o['day']=pd.to_datetime(o.created_at).dt.normalize();o['city']=o.s.map(shop.city)
o=o[o.s.isin(shop.index[shop.opened_at<str(o.day.min().date())])].copy()
item=pd.read_csv(src/'order_items.csv').merge(o[['order_id','city','day']],on='order_id')
mid=o.day.min()+pd.Timedelta(days=20)
v=item[item.day<=mid].groupby(['city','sku']).unit_price.median()
price=item.unit_price.fillna(pd.Series(item.set_index(['city','sku']).index.map(v).to_numpy(),index=item.index))
assert price.notna().all()
cash=(item.qty*price).groupby(item.order_id).sum()
o['paid']=o.status.str.lower().str.strip().eq('paid')
o['sale']=o.order_id.map(cash)*o.paid
g=o.groupby(['s','day']).agg(n=('paid','size'),p=('paid','sum'),cash=('sale','sum')).reset_index()
g['dow']=g.day.dt.dayofweek;g['weekend']=g.dow>=5;g['half']=(g.day>mid).astype(int)
r={}
for name,num,den in [('traffic','n',None),('pay','p','n'),('basket','cash','p')]:
    numg=g.groupby(['s','weekend','half'])[num].transform('sum')
    denom=pd.Series(1,index=g.index) if den is None else g[den]
    denomg=denom.groupby([g.s,g.weekend,g.half]).transform('sum')
    expected=denom*numg/denomg
    daily=pd.DataFrame({'dow':g.dow,'half':g.half,'actual':g[num],'expected':expected}).groupby(['half','dow']).sum()
    profile=(daily.actual/daily.expected-1).unstack().to_numpy()
    a,b=profile
    obs=float(a@b)
    perm=[]
    for weekdays in itertools.permutations(range(5)):
        for end in ([5,6],[6,5]):
            perm.append(a@b[list(weekdays)+end])
    r[name]=dict(first_percent=(100*a).tolist(),second_percent=(100*b).tolist(),corr=float(np.corrcoef(a,b)[0,1]),one_sided_p=float(np.mean(np.array(perm)>=obs-1e-14)))
(d/'calendar_repeat.json').write_text(json.dumps(r,indent=2))
for k,v in r.items():print(k,round(v['corr'],3),round(v['one_sided_p'],3))

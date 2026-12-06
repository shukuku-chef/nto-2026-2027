"""Empirical WAPE minimum for fixed group profiles on open-shop days; diagnostic only."""
from cafe_cold import rows,daily,pd,folder
import json
d=daily(rows)
d=d[d.open].copy()
d['dow']=d.date.dt.weekday
d['week']=d.date.dt.isocalendar().week.astype(int)
results=[]
for factors in [['shop_id','weekend'],['shop_id','dow'],['city','week','weekend'],['shop_id','week','weekend'],['shop_id','week','dow']]:
    g=d.groupby(factors)
    n=g.revenue.size()
    m=g.revenue.transform('median')
    results.append(dict(factors='+'.join(factors),n=len(d),groups=len(n),size_min=int(n.min()),size_q25=float(n.quantile(.25)),size_median=float(n.median()),size_max=int(n.max()),singleton=int(sum(n==1)),empirical_wape=float(abs(d.revenue-m).sum()/d.revenue.sum())))
pd.DataFrame(results).to_csv(folder/'cafe_family.csv',index=False)
print(pd.DataFrame(results).to_string(index=False))

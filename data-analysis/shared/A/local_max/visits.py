"""Estimate repeat-visit weekday changes using prior visits only; IDs are used solely as keys."""
from cafe import folder,root,shops,rows,daily,fixed_pair,wape
import numpy as np
import pandas as pd
import json
raw=pd.read_csv(root/'data/7/orders.csv').drop_duplicates()
lookup=shops.reset_index().set_index('terminal_id').shop_id
raw['shop_id']=raw.shop_id.fillna(raw.terminal_id.map(lookup))
raw['date']=pd.to_datetime(raw.created_at).dt.normalize()
visits=raw[['shop_id','customer_id','date']].drop_duplicates().sort_values('date')
visits['weekday']=visits.date.dt.weekday
def profile(past):
    dy=past.groupby(['shop_id','customer_id']).date.diff().dt.days
    return dict(observed=len(past),return_dates=int(dy.notna().sum()),week_multiple=int((dy%7==0).sum()),gap_median=float(dy.median()),gap7=int((dy==7).sum()),gap14=int((dy==14).sum()),gap21=int((dy==21).sum()))
def predictors(tr,va,cutoff,minimum=2):
    past=visits[visits.date<=cutoff]
    occasions=past.groupby(['shop_id','customer_id']).date.size()
    prior_counts=past.merge(occasions.rename('visits'),on=['shop_id','customer_id'])
    usual=prior_counts.groupby(['shop_id','customer_id','weekday']).size().rename('visits').reset_index()
    # Act on recurrent people with two earlier visits on the same weekday.
    regular=usual[usual.visits>=minimum].groupby(['shop_id','weekday']).size().unstack(fill_value=0).reindex(index=shops.index,columns=range(7)).fillna(0)
    # Estimate excess revisit probability for such pairs from historical forecast origins.
    successes=0;total=0;base=0
    for date in past.date.sort_values().unique()[7:]:
        earlier=past[past.date<date]; actual=past[past.date==date]
        known=earlier.groupby(['shop_id','customer_id']).size().index
        seen=earlier
        dow=pd.Timestamp(date).weekday()
        seen=seen[seen.weekday==dow].groupby(['shop_id','customer_id']).size()
        keys=seen.index[seen>=minimum]
        if len(keys):
            today=pd.MultiIndex.from_frame(actual[['shop_id','customer_id']])
            typical=known.difference(keys)
            frequency=pd.Series(typical.isin(today),index=typical).groupby(level='shop_id').mean()
            successes+=keys.isin(today).sum();total+=len(keys)
            base+=frequency.reindex(keys.get_level_values('shop_id')).fillna(0).sum()
    delta=(successes-base)/(total+25)
    origin=va.assign(dow=va.date.dt.weekday)
    extra=np.array([regular.at[s,d]-regular.loc[s].mean() for s,d in zip(origin.shop_id,origin.dow)])
    n=raw[raw.date<=cutoff].groupby('shop_id').size()
    value=tr.groupby('shop_id').revenue.sum()/n
    worth=va.shop_id.map(value).fillna(value.mean()).to_numpy()
    return np.where(va.open,extra*worth*delta,0),dict(events=int(successes),opportunities=total,expected_uniform=float(base),eligible=int(regular.sum().sum()),extra_rate=float(delta))
if __name__=='__main__':
    d=visits.copy()
    p=profile(d)
    rng=np.random.default_rng(1161)
    simulated=[]
    # Shuffle anonymised customer assignments within the same shop, fixing daily traffic and customer frequency.
    for _ in range(99):
        perm=d[['shop_id','customer_id','date']].copy()
        perm['customer_id']=perm.groupby('shop_id').customer_id.transform(lambda x:rng.permutation(x.to_numpy()))
        sim=profile(perm.drop_duplicates(['shop_id','customer_id','date']))
        simulated.append(sim['week_multiple'])
    windows=[('main','2026-09-02',14),('main','2026-09-09',14),('main','2026-09-16',14),('31day','2026-08-30',31),('late','2026-09-20',10),('early','2026-08-26',4)]
    windows += [('weekly',str(dt.date()),7) for dt in pd.date_range('2026-08-26',periods=5,freq='7D')]
    result=[]
    for group,ds,h in windows:
        end=pd.Timestamp(ds);tr=daily(rows[rows.date<=end]);va=daily(rows[(rows.date>end)&(rows.date<=end+pd.Timedelta(days=h))])
        base=fixed_pair(tr,va,end)[1]
        delta,info=predictors(tr,va,end)
        once,single=predictors(tr,va,end,minimum=1)
        result.append(dict(group=group,date=ds,h=h,B=wape(va.revenue,base),conditional=wape(va.revenue,base+delta),one_or_more=wape(va.revenue,base+once),once_events=single['events'],once_exposure=single['opportunities'],once_extra_rate=single['extra_rate'],**info))
    pd.DataFrame(result).to_csv(folder/'visits.csv',index=False)
    stats=dict(**p,orders=len(raw),network_customers=raw.customer_id.nunique(),pairs=visits.groupby(['shop_id','customer_id']).ngroups,null_week_mean=float(np.mean(simulated)),null_week_interval=np.quantile(simulated,[.025,.975]).tolist(),null_samples=len(simulated))
    (folder/'visit_stats.json').write_text(json.dumps(stats,indent=2))
    print(stats);print(pd.DataFrame(result)[['group','date','B','conditional','eligible','events','opportunities']])

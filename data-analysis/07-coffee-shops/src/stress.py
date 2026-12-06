"""Stress-check the fixed half-blend, and estimate conditional process noise."""
from compare import grid
from forecast import *

def fixed_pair(tr,va,end):
    a=reference(tr,va)
    alt=apply(train_model(tr,end,grid['pooled']),va)
    return a,.5*(a+alt)
def run():
    start=pd.Timestamp('2026-08-20');last=pd.Timestamp('2026-09-30')
    rows_out=[]
    for length in [7,10,14,21,28,31]:
        for end in pd.date_range(start+pd.Timedelta('9 days'),last-pd.Timedelta(days=length),freq='3D'):
            tr=daily(rows[rows.date<=end])
            va=daily(rows[(rows.date>end)&(rows.date<=end+pd.Timedelta(days=length))])
            a,p=fixed_pair(tr,va,end)
            rows_out.append(dict(end=str(end.date()),horizon=length,A=wape(va.revenue,a),B=wape(va.revenue,p)))
    scores=pd.DataFrame(rows_out)
    scores['gain']=scores.A-scores.B
    return scores
def noise(cutoff):
    rng=np.random.default_rng(607)
    tr=daily(rows[rows.date<=cutoff])
    data=tr[tr.open].merge(totals,on=['shop_id','date'])
    past=rows[rows.date<=cutoff].copy()
    prices=past.groupby(['city','sku']).unit_price.transform('median')
    past['sale']=past.qty*past.unit_price.fillna(prices)
    unit=past.groupby(['order_id','city']).sale.sum().reset_index()
    paid=data.paid.sum()/data.n.sum()
    error=denom=0.
    for (_,week),table in data.groupby(['shop_id','weekend']):
        c=table.city.iloc[0];basket=unit.loc[unit.city==c,'sale'].to_numpy()
        n=2000
        sizes=rng.poisson(table.n.mean()*paid,n)
        cumulative=np.r_[0,np.cumsum(rng.choice(basket,sizes.sum()))]
        summ=np.diff(cumulative[np.r_[0,sizes.cumsum()]])
        error+=len(table)*np.abs(summ-np.median(summ)).mean()
        denom+=len(table)*summ.mean()
    return error/denom
if __name__=='__main__':
    scores=run()
    scores.to_json(here/'rolling.json',orient='records',indent=2)
    print(scores.groupby('horizon').gain.agg(['mean','min','max','size',lambda x:(x>0).sum()]))
    print('compound_poisson_noise',noise(pd.Timestamp('2026-09-30')))

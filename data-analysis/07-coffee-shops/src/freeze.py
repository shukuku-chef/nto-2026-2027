"""Repeat paired checks, preserve the final fitted forecast, and validate it."""
from compare import grid
from forecast import *
from stress import fixed_pair
from predict import forecast
import hashlib

def block_interval(frame,a,b):
    diff=np.abs(frame.revenue-a)-np.abs(frame.revenue-b)
    d=pd.DataFrame(dict(day=frame.date,delta=diff,den=frame.revenue)).groupby('day').sum()
    rng=np.random.default_rng(913)
    start=rng.integers(len(d),size=(4000,int(np.ceil(len(d)/7))))
    idx=((start[:,:,None]+np.arange(7))%len(d)).reshape(len(start),-1)[:,:len(d)]
    delta=d.delta.to_numpy()[idx].sum(1)/d.den.to_numpy()[idx].sum(1)
    return np.quantile(delta,[.025,.975]).tolist()
if __name__=='__main__':
    compare=[]
    for ds,length in windows:
        end=pd.Timestamp(ds)
        tr=daily(rows[rows.date<=end])
        va=daily(rows[(rows.date>end)&(rows.date<=end+pd.Timedelta(days=length))])
        a,b=fixed_pair(tr,va,end)
        record=dict(cutoff=ds,horizon=length,A=wape(va.revenue,a),B=wape(va.revenue,b),gain_ci95=block_interval(va,a,b))
        compare.append(record)
    assert all(r['B']<r['A'] for r in compare[:4])
    tr=daily(rows)
    # Use a complete future calendar week when all scheduled shops have opened.
    monday=pd.to_datetime(shops.opened_at).max()+pd.Timedelta('7 days')
    monday+=pd.Timedelta(days=(7-monday.dayofweek)%7)
    dummy=pd.MultiIndex.from_product([shops.index,pd.date_range(monday,periods=7)],names=['shop_id','date']).to_frame(index=False)
    _,p=fixed_pair(tr,annotate(dummy),tr.date.max())
    levels={id:vals.tolist() for id,vals in zip(shops.index,p.reshape(len(shops),7))}
    m=dict(version='B_7_v1',levels=levels,open_dates=shops.opened_at.to_dict(),hierarchical_config=asdict(grid['pooled']),A_7_v3_weight=.5,cutoff=str(tr.date.max().date()))
    (here/'model.json').write_text(json.dumps(m,indent=2))
    out=root/'outbox/B_7_v1.csv'
    answer=forecast(sample,m)
    assert sample.key.equals(answer.key) and (answer.revenue>=0).all()
    _,direct=fixed_pair(tr,annotate(test),tr.date.max())
    assert np.array_equal(direct.round(2),answer.revenue.to_numpy())
    answer.to_csv(out,index=False)
    info=dict(task=7,version='B_7_v1',metric='WAPE',folds=compare,rows=len(sample),sha256=hashlib.sha256(out.read_bytes()).hexdigest(),noise_assumption='independent compound Poisson sales: simulation WAPE 0.16265, not a proven bound')
    out.with_suffix('.json').write_text(json.dumps(info,indent=2))
    print(info)

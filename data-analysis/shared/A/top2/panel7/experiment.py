"""Nested rolling-origin, direct multi-horizon panel residuals for 24 shops."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

folder=Path(__file__).resolve().parent
root=folder.parents[3]
sys.path.insert(0,str(root/'work/B/7'))
from stress import fixed_pair
from forecast import rows,daily,shops,totals,annotate
actual=daily(rows)
start=actual.date.min()
last=actual.date.max()
products=pd.read_csv(root/'data/7/products.csv').set_index('sku')
strategies=['base','ridge20','ridge45','tree20']

def make_origin(end):
    history=rows[rows.date<=end].copy()
    tr=daily(history)
    # Forecast takes the future calendar, never the future transaction table.
    dates=pd.date_range(end+pd.Timedelta(days=1),min(last,end+pd.Timedelta(days=31)))
    calendar=pd.MultiIndex.from_product([shops.index,dates],names=['shop_id','date']).to_frame(index=False)
    va=annotate(calendar)
    va['baseline']=fixed_pair(tr,va,end)[1]
    va['horizon']=(va.date-end).dt.days
    va['weekend']=va.weekend.astype(float)
    va['age']=np.minimum(365,(va.date-pd.to_datetime(va.shop_id.map(shops.opened_at))).dt.days)
    va['sat']=va.date.dt.weekday.eq(5).astype(float)
    va['fri']=va.date.dt.weekday.eq(4).astype(float)
    va['income']=np.log1p(va.baseline)
    hist=tr[tr.open].merge(totals,on=['shop_id','date'])
    history['drink']=history.sku.map(products.category).isin(['кофе','напитки']).astype(float)
    dayitems=history.groupby(['shop_id','date']).agg(lines=('sku','size'),quantity=('qty','sum'),drink=('drink','mean'))
    hist=hist.join(dayitems,on=['shop_id','date'])
    hist['rate']=hist.paid/hist.n
    hist['ticket']=hist.revenue/hist.paid
    hist['units']=hist.quantity/hist.paid
    hist['lines']=hist.lines/hist.paid
    features=['horizon','weekend','age','sat','fri','income','seats']
    # Relative deviations normalize different-sized locations. History ends at end for all horizons.
    fields=['n','rate','ticket','units','lines','drink','revenue']
    level=hist.groupby('shop_id')[fields].mean()
    va['days_seen']=va.shop_id.map(hist.groupby('shop_id').size()).fillna(0)
    va['cold']=va.days_seen.eq(0)
    features.extend(['days_seen','cold'])
    for n in (1,7,14):
        short=hist[hist.date>end-pd.Timedelta(days=n)].groupby('shop_id')[fields].mean()
        ratio=(short/(level+1e-8)-1).clip(-1,1)
        for f in fields:
            col=f'{f}_r{n}'
            va[col]=va.shop_id.map(ratio[f]).fillna(0)
            features.append(col)
    same=hist.groupby(['shop_id',hist.date.dt.weekday]).revenue.mean()
    idx=pd.MultiIndex.from_arrays([va.shop_id,va.date.dt.weekday])
    va['same_weekday']=(same.reindex(idx).to_numpy()/(va.shop_id.map(level.revenue).to_numpy()+1e-8)-1)
    va['same_weekday']=va.same_weekday.fillna(0).clip(-1,1)
    features.append('same_weekday')
    va['origin']=end
    # Label join occurs after prediction and feature calculation.
    return va.merge(actual[['shop_id','date','revenue']],on=['shop_id','date'],validate='one_to_one'),features

def numbers(train,va,cols):
    ref=va.baseline.to_numpy()
    if train.empty:return {s:ref for s in strategies}
    a=train[cols].to_numpy(dtype=float);b=va[cols].to_numpy(dtype=float)
    y=(train.revenue-train.baseline)/10000
    # Multiple earlier origins can predict the same shop/day. Preserve one unit of total weight per shop/day.
    w=1/train.groupby(['shop_id','date']).date.transform('size').to_numpy()
    scale=StandardScaler().fit(a,sample_weight=w)
    ridge=Ridge(alpha=300,fit_intercept=False).fit(scale.transform(a),y,sample_weight=w)
    # Restricted tree capacity and 20% blend protect the short history.
    tree=HistGradientBoostingRegressor(max_iter=45,max_leaf_nodes=5,min_samples_leaf=65,learning_rate=.04,l2_regularization=40,random_state=912,early_stopping=False).fit(a,y,sample_weight=w)
    def bounded(res):
        return np.maximum(0,ref+np.clip(res*10000,-.12*ref,.12*ref))
    return {'base':ref,'ridge20':bounded(.20*ridge.predict(scale.transform(b))),'ridge45':bounded(.45*ridge.predict(scale.transform(b))),'tree20':bounded(.20*tree.predict(b))}

def loss(y,p):
    return float(abs(y-p).sum()/y.sum()) if y.sum() else None
def main():
    chunks=[];origin_start=start+pd.Timedelta(days=6)
    for end in pd.date_range(origin_start,last-pd.Timedelta(days=1)):
        frame,cols=make_origin(end);chunks.append(frame)
    data=pd.concat(chunks,ignore_index=True)
    opened=data[data.open].copy()
    pool_cutoffs=sorted(set(opened.origin))
    # For inner scoring select preceding weekly origins whose seven-day validation interval is fully before the outer cutoff.
    cache={}
    def preds(end):
        if end not in cache:
            tr=opened[opened.date<=end]
            va=opened[opened.origin==end]
            assert tr.empty or tr.date.max()<=end<va.date.min()
            cache[end]=(va,numbers(tr,va,cols))
        return cache[end]
    results=[]
    for h in (7,14,21,28,31):
        cuts=list(pd.date_range(origin_start,last-pd.Timedelta(days=h),freq='3D'))
        fixed={7:[],14:['2026-09-02','2026-09-09','2026-09-16'],21:[],28:[],31:['2026-08-30']}[h]
        cuts=sorted(set(cuts)|set(map(pd.Timestamp,fixed)))
        for end in cuts:
            va,options=preds(end)
            keep=va.horizon.to_numpy()<=h
            va=va.loc[keep]
            inner=[x for x in pool_cutoffs if x>=origin_start+pd.Timedelta(days=7) and x+pd.Timedelta(days=7)<=end and (end-x).days%7==0]
            risks={s:[] for s in strategies}
            for x in inner:
                iv,ip=preds(x);take=iv.horizon.to_numpy()<=7
                for s in strategies:risks[s].append(loss(iv.revenue.to_numpy()[take],ip[s][take]))
            # At least two full, nonoverlapping inner weeks are required for an empirical choice.
            chosen=min(strategies,key=lambda s:np.mean(risks[s])) if len(inner)>=2 else 'base'
            out={s:pred[keep] for s,pred in options.items()}
            out['nested']=out[chosen]
            tr=opened[opened.date<=end]
            for s,p in out.items():
                target=va.revenue.to_numpy()
                cold=va.cold.to_numpy()
                results.append(dict(h=h,end=str(end.date()),method=s,wape=loss(target,p),cold_rows=int(cold.sum()),cold_wape=loss(target[cold],p[cold]),known_wape=loss(target[~cold],p[~cold]),chosen=chosen,inner_windows=len(inner),available_dates=tr.date.nunique(),max_train_h=int(tr.horizon.max()) if len(tr) else 0))
    df=pd.DataFrame(results);df.to_csv(folder/'folds.csv',index=False)
    print(df.pivot_table(index='h',columns='method',values='wape').round(7))
    print(df.query("h==31 and end=='2026-08-30'")[['method','wape','cold_rows','cold_wape','inner_windows','available_dates','max_train_h']])
if __name__=='__main__':main()

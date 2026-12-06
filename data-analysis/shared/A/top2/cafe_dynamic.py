"""Predict latent visit-rate changes from lagged same-city store traffic at forecast origin."""
from cafe_cold import folder,pd,np,rows,totals,daily,fixed_pair,wape
from sklearn.linear_model import Ridge

def adjustment(tr,va,end,mode):
    hist=tr[tr.open].merge(totals,on=['date','shop_id'])
    # Remove store means, common weekend uplift, and city volume before fitting dynamics.
    counts=hist.groupby(['shop_id','weekend']).n.agg(['sum','size'])
    counts['avg']=counts['sum']/counts['size']
    hist=hist.join(counts.avg.rename('expected'),on=['shop_id','weekend'])
    scope='city' if mode=='city' else 'shop_id'
    z=hist.groupby([scope,'date'])[['n','expected']].sum()
    z['relative']=np.log((z.n+2)/(z.expected+2))
    predictions={}
    shared=None
    if mode=='pooled':
        xx=[];yy=[]
        for _,group in z.groupby(level=0):
            ser=group.relative.droplevel(0).sort_index()
            lag=pd.concat([ser.shift(1),ser.shift(7)],axis=1)
            use=lag.notna().all(axis=1)
            if use.any():
                xx.extend(lag[use].to_numpy());yy.extend(ser[use].to_numpy())
        if len(yy)>=12:
            shared=Ridge(alpha=15,fit_intercept=False).fit(np.array(xx),np.array(yy))
    for label,sub in z.groupby(level=0):
        s=sub.relative.droplevel(0).sort_index()
        design=pd.concat([s.shift(1).rename('day'),s.shift(7).rename('week')],axis=1)
        good=design.notna().all(axis=1)
        if shared is None and sum(good)<10:
            predictions[label]={};continue
        model=shared if shared is not None else Ridge(alpha=1.5,fit_intercept=False).fit(design[good],s[good])
        history=s.to_dict(); fc={}
        for dt in pd.date_range(end+pd.Timedelta(days=1),va.date.max()):
            lhs=history.get(dt-pd.Timedelta(1,'d'),0)
            rhs=history.get(dt-pd.Timedelta(7,'d'),0)
            effect=np.clip(np.dot(model.coef_,[lhs,rhs]),-.10,.10)
            history[dt]=effect;fc[dt]=effect
        predictions[label]=fc
    return np.exp([predictions.get(label,{}).get(dt,0.) for label,dt in zip(va[scope],va.date)])
if __name__=='__main__':
    r=[]
    for group,ds,h in [('month','2026-08-30',31),('late','2026-09-20',10),*[('main',ds,14) for ds in ['2026-09-02','2026-09-09','2026-09-16']],*[('week',str(t.date()),7) for t in pd.date_range('2026-08-26',periods=5,freq='7D')]]:
        end=pd.Timestamp(ds);tr=daily(rows[rows.date<=end]);va=daily(rows[(rows.date>end)&(rows.date<=end+pd.Timedelta(days=h))]);ref=fixed_pair(tr,va,end)[1]
        for mode in ['B_7_v1','city','store','pooled']:
            p=ref if mode=='B_7_v1' else ref*adjustment(tr,va,end,mode)
            r.append(dict(window=group,date=ds,mode=mode,wape=wape(va.revenue,p)))
    d=pd.DataFrame(r);d.to_csv(folder/'cafe_dynamic.csv',index=False)
    print(d.groupby(['window','mode']).wape.mean())

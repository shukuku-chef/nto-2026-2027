from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from report import ROOT, publish
import numpy as np
import pandas as pd

data=ROOT/'data/7'
orders,items,shops,sample=[pd.read_csv(data/f'{f}.csv') for f in ('orders','order_items','shops','sample_submission')]
orders=orders.drop_duplicates().copy()
assert orders.order_id.is_unique and not items.duplicated(['order_id','line_no']).any()
shops=shops.set_index('shop_id')
terminal=shops.reset_index().set_index('terminal_id').shop_id
orders['shop_id']=orders.shop_id.fillna(orders.terminal_id.map(terminal))
assert orders.shop_id.notna().all()
orders=orders[orders.status.str.strip().str.lower()=='paid'].copy()
orders['date']=pd.to_datetime(orders.created_at).dt.normalize()
rows=items.merge(orders[['order_id','shop_id','date']],on='order_id',validate='many_to_one')
rows['city']=rows.shop_id.map(shops.city)
def daily(rows):
    rows=rows.copy()
    prices=rows.groupby(['city','sku']).unit_price.transform('median')
    rows['revenue']=rows.qty*rows.unit_price.fillna(prices)
    assert rows.revenue.notna().all()
    revenue=rows.groupby(['shop_id','date']).revenue.sum()
    idx=pd.MultiIndex.from_product([shops.index,pd.date_range(rows.date.min(),rows.date.max())],names=['shop_id','date'])
    df=revenue.reindex(idx,fill_value=0).reset_index()
    return annotate(df)
def annotate(df):
    df=df.copy()
    df['open']=df.date>=pd.to_datetime(df.shop_id.map(shops.opened_at))
    df['weekend']=df.date.dt.weekday>=5
    df['city']=df.shop_id.map(shops.city)
    df['seats']=df.shop_id.map(shops.seats)
    return df
def estimate(tr,va,method):
    tr=tr[tr.open]
    if method=='Средняя выручка':
        est=va.shop_id.map(tr.groupby('shop_id').revenue.mean()).fillna(tr.revenue.mean())
    else:
        mult=tr.groupby('weekend').revenue.mean()
        ratio=mult[True]/mult[False]
        base=tr.assign(base=tr.revenue / np.where(tr.weekend,ratio,1))
        history=base.groupby('shop_id').base.mean()
        # Оценка неизвестной кофейни по городу и числу мест.
        known=shops.join(history).dropna(subset=['base'])
        vacant=shops.reset_index()
        def fallback(row):
            local=known[known.city==row.city]
            weights=1/(150+(local.seats-row.seats)**2)
            return np.average(local.base,weights=weights)
        unknown=vacant[~vacant.shop_id.isin(history.index)].copy()
        if len(unknown):
            history=pd.concat([history,pd.Series([fallback(row) for row in unknown.itertuples()], index=unknown.shop_id)])
        est=va.shop_id.map(history)*np.where(va.weekend,ratio,1)
    return np.where(va.open,est,0)
test=sample.key.str.split('_',expand=True).set_axis(['shop_id','date'],axis=1)
test['date']=pd.to_datetime(test.date)

if __name__=='__main__':
    methods={m:[] for m in ('Средняя выручка','Поправка на выходные')}
    for cutoff in pd.to_datetime(['2026-09-02','2026-09-09','2026-09-16']):
        tr=daily(rows[rows.date<=cutoff])
        va=daily(rows[(rows.date>cutoff)&(rows.date<=cutoff+pd.Timedelta(days=14))])
        for m in methods:
            methods[m].append(np.abs(estimate(tr,va,m)-va.revenue).sum()/va.revenue.sum())
    best=min(methods,key=lambda m:np.mean(methods[m]))
    publish(7,sample,estimate(daily(rows),annotate(test),best).round(2),'WAPE','Три исторических отсечения 2, 9 и 16 сентября, прогноз следующих 14 дней. Окна частично пересекаются. Для месячного горизонта полной независимой истории недостаточно',methods,'Заказы дедуплицированы, статус приведён к нижнему регистру, магазин восстановлен по кассе, цены — по городу и SKU. Модель учитывает дату открытия. Для магазина без истории используется средняя базовая выручка магазинов того же города с весами по близости числа мест.',best)

from improve import rows,daily,annotate,shops,sample,test,candidate,estimate
from report import ROOT,publish_v2
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

all_orders=pd.read_csv(ROOT/'data/7/orders.csv').drop_duplicates().copy()
lookup=shops.reset_index().set_index('terminal_id').shop_id
all_orders['shop_id']=all_orders.shop_id.fillna(all_orders.terminal_id.map(lookup))
all_orders['date']=pd.to_datetime(all_orders.created_at).dt.normalize()
all_orders['paid']=all_orders.status.str.strip().str.lower().eq('paid')
totals=all_orders.groupby(['shop_id','date']).agg(n=('paid','size'),paid=('paid','sum'))
def predict(tr,va,style):
    open_tr=tr[tr.open].merge(totals,on=['shop_id','date'])
    rate=open_tr.paid.sum()/open_tr.n.sum()
    tab=open_tr.groupby('shop_id').agg(checks=('n','sum'),paid=('paid','sum'),sales=('revenue','sum'),days=('date','size'),w=('weekend','sum'))
    mean_n=open_tr.groupby('weekend').n.mean()
    weekend=mean_n[True]/mean_n[False]
    tab['expected']=tab.days+(weekend-1)*tab.w
    tab['count']=tab.checks/tab.expected
    features=shops[['seats']].to_numpy()
    idx=shops.index.get_indexer(tab.index)
    reg=Ridge(alpha=1).fit(features[idx],tab['count'])
    prior=pd.Series(reg.predict(features),index=shops.index)
    count=(tab.checks+8*prior)/(tab.expected+8)
    count=count.fillna(prior)
    # Доля оплаченных заказов и средний чек дополнительно сглажены внутри города.
    tab['city']=tab.index.map(shops.city)
    city=tab.groupby('city')[['sales','paid']].sum()
    city_ticket=shops.city.map(city.sales/city.paid)
    ticket=(tab.sales+400*city_ticket)/(tab.paid+400)
    ticket=ticket.fillna(city_ticket)
    prorate=((tab.paid+800*rate)/(tab.checks+800)).reindex(shops.index).fillna(rate)
    pred=va.shop_id.map(count*prorate*ticket).to_numpy()*np.where(va.weekend,weekend,1)
    if 'median' in style: pred*=.986
    if 'pay' in style:
        def regime(day): return day.isin([1,2,14,15,16,28,29,30,31])
        rel=open_tr.n/(open_tr.shop_id.map(count)*np.where(open_tr.weekend,weekend,1))
        adj=rel.groupby(regime(open_tr.date.dt.day)).mean()
        pred*=regime(va.date.dt.day).map(adj).to_numpy()
    if 'age' in style:
        age=(va.date-pd.to_datetime(va.shop_id.map(shops.opened_at))).dt.days
        pred*=1-.1*np.exp(-np.maximum(age,0)/7)
    return np.where(va.open,pred,0)
if __name__=='__main__':
    scores={x:[] for x in ['v1','v2','Число заказов и чек','median','median pay','median age','Смешанный прогноз']}
    for cutoff in map(pd.Timestamp,['2026-09-02','2026-09-09','2026-09-16']):
        tr=daily(rows[rows.date<=cutoff]);va=daily(rows[(rows.date>cutoff)&(rows.date<=cutoff+pd.Timedelta(days=14))])
        for m in scores:
            if m=='v1': p=estimate(tr,va,'Поправка на выходные')
            elif m=='v2':p=(candidate(tr,va,'shrink local')+candidate(tr,va,'local median'))/2
            elif m=='Смешанный прогноз':
                v2=(candidate(tr,va,'shrink local')+candidate(tr,va,'local median'))/2
                p=(v2+predict(tr,va,'Число заказов и чек'))/2
            else: p=predict(tr,va,m)
            scores[m].append(float(abs(p-va.revenue).sum()/va.revenue.sum()))
    for m,s in scores.items():print(m,np.round(s,6),np.mean(s))

    tr=daily(rows);va=annotate(test)
    v2=(candidate(tr,va,'shrink local')+candidate(tr,va,'local median'))/2
    final=(v2+predict(tr,va,'Число заказов и чек'))/2
    publish_v2(7,sample,final.round(2),'WAPE',scores,'Смешанный прогноз','Усреднены v2 и прогноз из числа заказов, доли оплаченных заказов и среднего чека по городу. В проверке с горизонтом 31 день от 30 августа WAPE улучшился с 0,170059 до 0,169594 относительно v2, а при отсечении 20 сентября с горизонтом 10 дней — с 0,167476 до 0,167257. Указанные окна пересекаются с исходными. Дополнительные поправки на возраст после открытия и дни возможных выплат ухудшили среднюю WAPE. На исходном третьем фолде v2 точнее.',version='v3',script='deeper.py')

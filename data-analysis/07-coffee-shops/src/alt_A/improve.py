from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from report import ROOT, publish_v2
from solve import rows,daily,annotate,shops,sample,test,estimate
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

def candidate(tr,va,style):
    tr=tr[tr.open].copy();va=va.copy()
    tr['dow']=tr.date.dt.dayofweek;va['dow']=va.date.dt.dayofweek
    base=estimate(tr,va,'Поправка на выходные')
    # Календарные множители оцениваются относительно среднего конкретного магазина.
    avg=tr.groupby('shop_id').revenue.transform('mean')
    rel=tr.revenue/avg
    w=rel.groupby(tr.weekend).mean()
    weekend=w[True]/w[False]
    local=rel.groupby([tr.shop_id,tr.weekend]).mean().unstack()
    local_ratio=local[True]/local[False]
    tr['base']=tr.revenue/np.where(tr.weekend,weekend,1.)
    hist=tr.groupby('shop_id').base.mean()
    known=shops.join(hist).dropna(subset='base')
    features=ColumnTransformer([('seats',StandardScaler(),['seats']),('city',OneHotEncoder(handle_unknown='ignore'),['city'])])
    model=make_pipeline(features,Ridge(alpha=1.)).fit(known,np.log(known.base))
    adjustment=np.exp(model.predict(shops))
    prior=pd.Series(adjustment,index=shops.index)
    n=tr.groupby('shop_id').size()
    if 'shrink' in style:
        hist=(hist*n+prior*5)/(n+5)
    hist=hist.fillna(prior).combine_first(prior)
    v=va.shop_id.map(hist).to_numpy()*np.where(va.weekend,weekend,1.)
    if 'local' in style:
        ratio=(local_ratio-weekend)*.35
        v*=1+va.shop_id.map(ratio).fillna(0).to_numpy()*(va.weekend.astype(float).to_numpy()-2/7)/weekend
    if 'median' in style: v*=.987
    if 'trend' in style:
        first=tr.date.min();last=tr.date.max(); mid=first+(last-first)/2
        change=tr[tr.date>mid].groupby('shop_id').base.mean()/tr[tr.date<=mid].groupby('shop_id').base.mean()
        v*=va.shop_id.map(change.clip(.85,1.15)).fillna(1).to_numpy()**.3
    if 'weekday' in style:
        split=rel.groupby(tr.dow).mean()
        wday=np.array([split[k]/w[k>=5] for k in va.dow])
        v*=wday**.4
    return np.where(va.open,v,0)

if __name__=='__main__':
    folds=[]
    for date in ['2026-09-02','2026-09-09','2026-09-16']:
        cutoff=pd.Timestamp(date)
        folds.append((daily(rows[rows.date<=cutoff]),daily(rows[(rows.date>cutoff)&(rows.date<=cutoff+pd.Timedelta('14 days'))])))
    styles=['v1','prior','shrink','shrink median','shrink local median','shrink local median trend','shrink local median weekday','local median','median','shrink local','local']
    styles.append('Сглаженный прогноз')
    results={}
    def predict(tr,va,style):
        if style=='Сглаженный прогноз':
            return (candidate(tr,va,'shrink local')+candidate(tr,va,'local median'))/2
        return estimate(tr,va,'Поправка на выходные') if style=='v1' else candidate(tr,va,style)
    for style in styles:
        scores=[]
        for tr,va in folds:
            pred=predict(tr,va,style)
            scores.append(np.abs(pred-va.revenue).sum()/va.revenue.sum())
        results[style]=scores
    chosen='Сглаженный прогноз'
    assert np.all(np.array(results[chosen])<results['v1'])
    publish_v2(7,sample,predict(daily(rows),annotate(test),chosen).round(2),'WAPE',results,chosen,'Среднее двух моделей с частичным сглаживанием эффекта выходных по магазину и прогнозом неизвестного магазина по городу и числу мест. В исходных заказах 1357 полных дублей, в позициях нет повторов ключа заказа и строки. После восстановления цен по 144 парам город–SKU нет пропусков и дней с нулевой выручкой после открытия. Локальный тренд и отдельные поправки по семи дням недели ухудшили среднюю оценку. Небольшой выигрыш на перекрывающихся фолдах требует осторожности.')

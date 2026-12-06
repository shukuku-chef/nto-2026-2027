from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from report import ROOT, publish
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import hstack,csr_matrix

data=ROOT/'data/4'
train,test,sample=[pd.read_csv(data/f'{f}.csv') for f in ('train','test','sample_submission')]
def features(d):
    f=d.floor
    return np.column_stack([np.log(d.area_m2), d.area_m2/50, d.rooms,d.balcony,d.metro_min/10,(d.year_built-1980)/20,d.floors_total/10,f/10,f==1,f==d.floors_total,d.month/6])
def estimate(tr,va,method):
    simple=method=='Характеристики квартиры'
    cats=['district','renovation']+([] if simple else ['house_id'])
    encoder=OneHotEncoder(handle_unknown='ignore').fit(tr[cats])
    def design(d):
        nums=features(d)
        if simple: nums=nums[:,:-1]
        return hstack([csr_matrix(nums),encoder.transform(d[cats])]).tocsr()
    a,b=design(tr),design(va)
    y=np.log(tr.price)
    model=Ridge(alpha=1,solver='lsqr',tol=1e-7)
    weights=np.ones(len(tr))
    for _ in range(3):
        model.fit(a,y,sample_weight=weights)
        r=y-model.predict(a)
        weights=np.minimum(1,.12/np.maximum(abs(r),1e-6))
    pred=model.predict(b)
    correction=np.var(r.clip(-.3,.3))
    return (np.exp(pred-correction)/500).round()*500

if __name__=='__main__':
    methods={m:[] for m in ('Характеристики квартиры','Дом и тренд')}
    for cutoff in (6,9,12):
        tr=train[train.month<=cutoff]; va=train[train.month.between(cutoff+1,cutoff+6)]
        for m in methods: methods[m].append(np.mean(abs(estimate(tr,va,m)/va.price-1)))
    best=min(methods,key=lambda m:np.mean(methods[m]))
    assert sample.listing_id.equals(test.listing_id)
    publish(4,sample,estimate(train,test,best),'MAPE','Три временных отсечения после месяцев 6, 9 и 12. Каждый горизонт равен шести месяцам, окна частично пересекаются',methods,'Регрессия логарифма цены учитывает свойства квартиры и района. В расширенной модели регуляризация сглаживает поправки каждого дома, месячный тренд экстраполируется на горизонт прогноза.',best)

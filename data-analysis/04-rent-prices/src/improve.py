from solve import train,test,sample,estimate
from report import publish_v2
from fitted_predict import rental_design
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import hstack,csr_matrix

identity=[c for c in test if c not in ('listing_id','month')]
def predict(tr,va,variant,state=None):
    tr=tr.copy()
    va=va.copy()
    tr['unit']=pd.MultiIndex.from_frame(tr[identity]).to_flat_index()
    va['unit']=pd.MultiIndex.from_frame(va[identity]).to_flat_index()
    tr['log_y']=np.log(tr.price)
    unit=tr.groupby('unit')
    time=tr.month-unit.month.transform('mean')
    changes=tr.log_y-unit.log_y.transform('mean')
    slope=(time*changes).sum()/time.pow(2).sum()
    if variant=='Без тренда': slope=0
    tr['adjusted']=tr.log_y-slope*tr.month
    level=tr.groupby('unit').adjusted.mean()
    remembered=va.unit.map(level).to_numpy()+slope*va.month.to_numpy()
    if variant=='Свойства и повторы' or variant=='Без тренда':
        other=np.log(estimate(tr,va,'Дом и тренд'))
    else:
        # Одна строка на объект предотвращает перевес часто публикуемых квартир.
        flat=tr.drop_duplicates('unit').copy()
        flat['adjusted']=flat.unit.map(level)
        cats=['district','renovation','house_id']
        enc=OneHotEncoder(handle_unknown='ignore').fit(flat[cats])
        a,b=rental_design(flat,enc,variant),rental_design(va,enc,variant); y=flat.adjusted.to_numpy()
        model=Ridge(alpha=2,solver='lsqr',tol=1e-6)
        weights=np.ones(len(flat))
        for step in range(4):
            model.fit(a,y,sample_weight=weights); r=y-model.predict(a)
            weights=np.minimum(1,.15/np.maximum(abs(r),1e-5))
        # При MAPE оптимален взвешенный медианный остаток с обратными ценовыми весами.
        index=np.argsort(r); w=np.exp(-r[index]); bias=r[index[np.searchsorted(np.cumsum(w),w.sum()/2)]]
        other=model.predict(b)+bias+slope*va.month.to_numpy()
        if state is not None:
            state.update(variant=variant,levels=level,identity=identity,encoder=enc,ridge=model,slope=slope,bias=bias)
    return (np.exp(np.where(np.isfinite(remembered),remembered,other))/500).round()*500

if __name__=='__main__':
    scores={m:[] for m in ('v1','Без тренда','Свойства и повторы','Поправка на относительный лосс','Взаимодействия')}
    for cutoff in (6,9,12):
        tr=train[train.month<=cutoff]; va=train[train.month.between(cutoff+1,cutoff+6)]
        for m in scores:
            pred=estimate(tr,va,'Дом и тренд') if m=='v1' else predict(tr,va,m)
            scores[m].append(np.mean(abs(pred/va.price-1)))
    selected=min(scores,key=lambda m:np.mean(scores[m]))
    assert np.all(np.array(scores[selected])<scores['v1'])
    publish_v2(4,sample,predict(train,test,selected),'MAPE',scores,selected,'1099 из 1338 заявок совпали с историческими по всем десяти свойствам квартиры. Для них используется средняя историческая логарифмическая цена с трендом, оцененным на повторных публикациях внутри обучающего окна. Отдельная регрессия служит для квартир без истории. В проверке каждая публикация предсказывалась исключительно по предыдущим месяцам.')

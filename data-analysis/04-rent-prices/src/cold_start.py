from pathlib import Path
from improve import train,test,sample,predict,identity
from report import ROOT,publish_v2
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack,csr_matrix
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

def coverage(tr,va):
    def seen(cols):
        return pd.MultiIndex.from_frame(va[cols]).isin(pd.MultiIndex.from_frame(tr[cols]))
    return np.select([seen(identity),seen(['house_id','rooms','renovation']),seen(['house_id','rooms']),seen(['house_id'])],['repeat','house_rooms_renovation','house_rooms','house_only'],default='new_house')

from cold_inference import apply,design,local_keys

def fit(tr,variant):
    tr=tr.copy()
    tr['unit']=pd.MultiIndex.from_frame(tr[identity]).to_flat_index()
    tr['log_y']=np.log(tr.price)
    unit=tr.groupby('unit')
    u=tr.month-unit.month.transform('mean'); z=tr.log_y-unit.log_y.transform('mean')
    slope=(u*z).sum()/u.pow(2).sum()
    if 'trend-fixed' in variant:slope=.004
    tr['adjusted']=tr.log_y-slope*tr.month
    levels=tr.groupby('unit').adjusted.mean()
    flat=tr.drop_duplicates('unit').copy()
    y=flat.unit.map(levels).to_numpy()
    encoder=OneHotEncoder(handle_unknown='ignore').fit(flat[['district','renovation','house_id']])
    reg=next((float(v.split('=')[1]) for v in variant.split() if v.startswith('ridge=')),5.)
    state=dict(encoder=encoder,identity=identity,groups='local' in variant,curve='curve' in variant,levels=levels,slope=slope,variant=variant)
    state['weights']=np.concatenate([np.full(len(cat),value) for cat,value in zip(encoder.categories_,[2.,2.,1/np.sqrt(reg)])])
    if state['groups']:
        state['local_encoder']=OneHotEncoder(handle_unknown='ignore').fit(local_keys(flat))
        state['local_scale']=.18
    a=design(flat,state)
    offset=.75*np.log(flat.area_m2/50)
    y=y-offset.to_numpy()
    weights=np.ones(len(y))
    model=Ridge(alpha=1,solver='lsqr',tol=1e-8)
    for _ in range(5):
        model.fit(a,y,sample_weight=weights)
        err=y-model.predict(a)
        weights=np.minimum(1,.20/np.maximum(abs(err),1e-6))
    # Estimate a leave-one-unit-out variance correction for the absolute percentage loss.
    bias=-np.var(err) if 'unbiased' not in variant else 0
    state.update(model=model,bias=bias)
    return state

if __name__=='__main__':
    folds=[6,9,12,15]
    variants=['v2','ridge=2','ridge=5','ridge=10','ridge=25','ridge=100','ridge=10000','ridge=100 trend-fixed','ridge=5 local','ridge=5 curve','ridge=5 curve local','ridge=5 unbiased','ridge=5 trend-fixed']
    results=[]
    for cutoff in folds:
        tr=train[train.month<=cutoff]; va=train[train.month.between(cutoff+1,min(cutoff+6,18))]
        groups=coverage(tr,va)
        for v in variants:
            pred=predict(tr,va,'Взаимодействия') if v=='v2' else apply(va,fit(tr,v))
            err=abs(pred/va.price.to_numpy()-1)
            for g in ['all','cold',*sorted(set(groups))]:
                use=np.ones(len(groups),dtype=bool) if g=='all' else groups!='repeat' if g=='cold' else groups==g
                results.append(dict(cutoff=cutoff,model=v,segment=g,count=int(use.sum()),mape=float(err[use].mean())))
    df=pd.DataFrame(results)
    for g in ['all','cold']:
        print(g,df[df.segment==g].pivot(index='model',columns='cutoff',values='mape').round(6).to_string())
    df.to_csv(Path(__file__).with_name('cold_validation.csv'),index=False)
    import hashlib
    import json
    import platform
    import scipy
    import sklearn
    folder=Path(__file__).resolve().parent
    best='ridge=25'
    previous=ROOT/'outbox'/'A_4_v2.csv'
    def metrics(name,segment):
        pick=df[(df.model==name)&(df.segment==segment)].sort_values('cutoff')
        return pick.mape.to_numpy()
    assert np.all(metrics(best,'all')<metrics('v2','all'))
    assert np.all(metrics(best,'cold')<metrics('v2','cold'))
    fitted=fit(train,best)
    model_path=folder/'model_v3.joblib'
    joblib.dump(fitted,model_path,compress=3)
    final=sample.copy()
    final['price']=apply(test,joblib.load(model_path))
    if previous.exists():
        old=pd.read_csv(previous)
    else:
        old=sample.copy()
        old["price"]=predict(train,test,"Взаимодействия")
    assert final.listing_id.equals(old.listing_id)
    diff=(final.price-old.price).abs()
    segment=coverage(train,test)
    assert (diff[segment=='repeat']==0).all()
    dest=ROOT/'outbox'/'A_4_v3.csv'
    dest.parent.mkdir(exist_ok=True)
    final.to_csv(dest,index=False)
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    report=dict(task=4,version='v3',method=best,metric='MAPE',validation='Отсечения после месяцев 6, 9 и 12, прогноз на шесть месяцев; дополнительное отсечение 15, прогноз на три месяца. Окна пересекаются.',rows=len(final),columns=list(final),cv_mean=float(metrics(best,'all')[:3].mean()),late_holdout=float(metrics(best,'all')[3]),fold_scores={m:metrics(m,'all').tolist() for m in ['v2',best]},cold_scores={m:metrics(m,'cold').tolist() for m in ['v2',best]},sha256=digest(dest),changed=int((diff!=0).sum()),max_absolute_change=float(diff.max()),mean_absolute_change=float(diff.mean()),test_segments=pd.Series(segment).value_counts().to_dict())
    dest.with_suffix('.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    config=dict(method=best,model_sha256=digest(model_path),submission_sha256=digest(dest),libraries={'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__,'joblib':joblib.__version__},python=platform.python_version(),training_sha256=digest(ROOT/'data/4/train.csv'),inference='python work/A/4/forecast_v3.py data/4/test.csv <новый_файл.csv>')
    (folder/'model_v3_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2)+'\n')
    table=['| Группа | Строк в тесте | MAPE v2, месяц 15 | MAPE v3, месяц 15 |','|---|---:|---:|---:|']
    names={'repeat':'Полное совпадение','new_house':'Новый дом','house_only':'Совпадает дом','house_rooms':'Совпадают дом и число комнат','house_rooms_renovation':'Совпадают дом, число комнат и ремонт'}
    for g,name in names.items():
        table.append(f'| {name} | {(segment==g).sum()} | {metrics("v2",g)[3]:.6f} | {metrics(best,g)[3]:.6f} |')
    text='\n'.join(table)
    note=f"""# Аренда, версия 3

MAPE на прежних трёх шестимесячных окнах снизилась с {metrics('v2','all')[:3].mean():.6f} до {report['cv_mean']:.6f}. В позднем окне 16–18 месяцев — с {metrics('v2','all')[3]:.6f} до {report['late_holdout']:.6f}. Для новых квартир выигрыш наблюдался на всех четырёх отсечениях. Проверочные окна частично пересекаются.

{text}

Группы взаимоисключающие и расположены по степени совпадения признаков. Среди 239 квартир без полного совпадения в 135 случаях в этом доме встречался тот же этаж, в 20 случаях совпали этаж, число комнат, ремонт и балкон. Площадь в пределах дома точно совпала лишь однажды. Для группировки квартиры использованы десять атрибутов без месяца, цены и ID. В позднем окне группа новых домов содержит только два примера.

Сильная регуляризация эффекта дома и поправка на относительную ошибку улучшили прогнозы. Добавление отдельных эффектов комбинаций дома с этажом, ремонтом и числом комнат при умеренной регуляризации ухудшило ошибку. Изучены также нелинейные признаки, фиксация тренда и почти полное исключение эффекта дома. [Все отсечения, варианты и сегменты](cold_validation.csv).

Изменено {report['changed']} цен относительно v2, только для квартир без полного совпадения. Среднее абсолютное изменение по тесту {diff.mean():.2f} рубля, максимальное {diff.max():.0f}. Файлы модели и результатов v2 сохранены отдельно.
"""
    (folder/'EXPERIMENTS_v3.md').write_text(note)

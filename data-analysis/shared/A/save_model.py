"""Fit the chosen model and save a local inference bundle, leaving outbox untouched."""
from pathlib import Path
import sys
import json
import hashlib
import platform
import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from fitted_predict import infer
from report import ROOT

task=int(sys.argv[1])
folder=Path(__file__).parent/str(task)
sys.path.insert(0,str(folder))
state={}
if task==1:
    from physical import train,test,alternative
    method='lat';version=3
    alternative(train,test,method,state)
elif task==3:
    from solve import train,test,estimate
    method='Радиальное расстояние';version=1
    estimate(train,test,method,state)
elif task==4:
    from improve import train,test,predict
    method='Взаимодействия';version=2
    predict(train,test,method,state)
elif task==7:
    from deeper import shops,rows,daily,annotate,candidate,predict,sample
    method='Смешанный прогноз';version=3;test=sample
    tr=daily(rows)
    # With fixed fitted shops the model has only two daily rates per shop.
    for label,date in [('weekday','2026-12-01'),('weekend','2026-12-05')]:
        future=annotate(pd.DataFrame({'shop_id':shops.index,'date':pd.Timestamp(date)}))
        prior=(candidate(tr,future,'shrink local')+candidate(tr,future,'local median'))/2
        state[label]=pd.Series((prior+predict(tr,future,'Число заказов и чек'))/2,index=shops.index)
    state['opened']=shops.opened_at
else:
    raise ValueError(task)
path=folder/'model.joblib'
joblib.dump(state,path,compress=3)
pred=infer(task,test,joblib.load(path))
out=ROOT/'outbox'/f'A_{task}_v{version}.csv'
head=pd.read_csv(out,nrows=0).columns
frame=pd.DataFrame({head[0]:test[head[0]],head[1]:pred})
assert frame.to_csv(index=False).encode()==out.read_bytes(), 'Fitted checkpoint differs from selected CSV'
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
datafiles=sorted((ROOT/'data'/str(task)).glob('*.csv'))
config=dict(task=task,version=f'v{version}',method=method,model_sha256=digest(path),submission_sha256=digest(out),libraries={name:module.__version__ for name,module in [('numpy',np),('pandas',pd),('scipy',scipy),('scikit-learn',sklearn),('joblib',joblib)]},python=platform.python_version(),inputs={p.name:digest(p) for p in datafiles},train_script=f'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python work/A/save_model.py {task}',validation=json.loads(out.with_suffix('.json').read_text())['validation'])
(folder/'model_config.json').write_text(json.dumps(config,indent=2,ensure_ascii=False)+'\n')
print(task,path.stat().st_size,config['submission_sha256'])

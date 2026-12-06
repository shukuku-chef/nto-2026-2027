import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
import scipy

def save_verified(task_dir, version, state, predictor, test, reference, target, parameters):
    directory=Path(task_dir)/'model'
    directory.mkdir(exist_ok=True)
    filename=directory/f'{version}.joblib'
    joblib.dump(state,filename,compress=3)
    loaded=joblib.load(filename)
    actual=np.asarray(predictor(loaded,test))
    baseline=pd.read_csv(reference).set_index('id').loc[test.id,target].to_numpy()
    delta=float(np.max(np.abs(actual-baseline)))
    if not np.allclose(actual,baseline,rtol=1.e-9,atol=1.e-10):
        raise ValueError(f'Проверка воспроизведения не пройдена, максимальное расхождение {delta}')
    config={'variant':version,'target':target,'model_file':filename.name,'reference':Path(reference).name,
            'parameters':parameters,'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,
            'scipy':scipy.__version__,'rows_verified':len(baseline),'max_abs_diff_after_reload':delta,
            'weights_sha256':hashlib.sha256(filename.read_bytes()).hexdigest(),'bytes':filename.stat().st_size,
            'python_source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(task_dir).glob('*.py'))}}
    (directory/f'{version}.json').write_text(json.dumps(config,indent=2,ensure_ascii=False))
    print(config,flush=True)

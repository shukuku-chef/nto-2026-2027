"""One-command train, serialize, reload and verify against the frozen result."""
from pathlib import Path
import os,sys
D=Path(__file__).resolve().parent
os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',TMPDIR=str(D/'tmp'))
sys.dont_write_bytecode=True
import argparse,hashlib,json
import joblib
import numpy as np
import pandas as pd
from release_models import train,predict
from ad9 import old
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    file=D/'release.json';cfg=json.loads(file.read_text())
    q=pd.read_csv(old.ROOT/'data/9/test.csv');dest=D/'model.joblib'
    if args.verify_only:
        model=joblib.load(dest);values=predict(model,q)
        saved=pd.read_csv(D/'submission.csv')
        assert saved.id.equals(q.id) and np.allclose(values,saved.is_ad,rtol=0,atol=1.e-12)
    else:
        at=pd.read_csv(old.ROOT/'data/9/train.csv')
        model=train(at,q,cfg);original=predict(model,q)
        joblib.dump(model,dest,compress=3);del model
        values=predict(joblib.load(dest),q)
        assert np.allclose(original,values,rtol=0,atol=1.e-12)
        submission=pd.DataFrame({'id':q.id,'is_ad':values})
        sample=pd.read_csv(old.ROOT/'data/9/sample_submission.csv')
        assert submission.columns.equals(sample.columns) and submission.id.equals(sample.id)
        assert submission.id.is_unique and np.isfinite(values).all() and np.all((values>=0)&(values<=1))
        submission.to_csv(D/'submission.csv',index=False)
    checks={'rows':len(q),'csv_sha256':hashlib.sha256((D/'submission.csv').read_bytes()).hexdigest(),
            'model_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'model_bytes':dest.stat().st_size,
            'prediction_range':[float(values.min()),float(values.max())],'model_reload_verified':True}
    if cfg.get('expected_csv_sha256'):assert cfg['expected_csv_sha256']==checks['csv_sha256']
    (D/'verification.json').write_text(json.dumps(checks,indent=2))
    print(checks)
if __name__=='__main__':main()

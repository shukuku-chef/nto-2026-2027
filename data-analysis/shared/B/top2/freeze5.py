from soft_profiles import *
from predict5 import run as predict_saved
import joblib
from hashlib import sha256
root=here.parents[2]
a=audit.train
b=pd.read_csv(root/'data/5/test.csv')
s=graded(a,b,save_state=True)
joblib.dump(s,here/'model5.joblib',compress=3)
pred=predict_saved(joblib.load(here/'model5.joblib'),b)
ref=expit(graded(a,b)['blend25'])
assert np.allclose(pred,ref,rtol=0,atol=1e-8)
sample=pd.read_csv(root/'data/5/sample_submission.csv')
assert sample.id.equals(b.id)
sample['fake']=pred
path=here/'B_5_profiles.csv';sample.to_csv(path,index=False)
(here/'5_snapshot.json').write_text(json.dumps(dict(csv_sha256=sha256(path.read_bytes()).hexdigest(),model_sha256=sha256((here/'model5.joblib').read_bytes()).hexdigest(),rows=len(b),max_diff=float(abs(pred-ref).max())),indent=2))

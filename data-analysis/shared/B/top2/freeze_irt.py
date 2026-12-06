from irt import *
from predict5_irt import irt_predict
from hashlib import sha256
import joblib
a=audit.train;root=here.parents[2]
b=pd.read_csv(root/'data/5/test.csv')
s=irt(a,b,save_state=True);s['reference']=mixture(a,b,2,return_state=True)
dest=here/'model5_irt.joblib'
joblib.dump(s,dest,compress=3)
p=irt_predict(joblib.load(dest),b);direct=expit(irt(a,b)['irt'])
assert np.allclose(p,direct,atol=1e-8,rtol=0)
sample=pd.read_csv(root/'data/5/sample_submission.csv');assert sample.id.equals(b.id)
sample['fake']=p
path=here/'B_5_irt.csv';sample.to_csv(path,index=False)
(here/'5_irt_snapshot.json').write_text(json.dumps(dict(csv_sha256=sha256(path.read_bytes()).hexdigest(),model_sha256=sha256(dest.read_bytes()).hexdigest(),max_diff=float(abs(p-direct).max()),rows=len(b)),indent=2))

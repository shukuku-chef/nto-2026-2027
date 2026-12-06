from quality import *
from predict2 import run_one
import joblib
import pandas as pd
from hashlib import sha256
states=[];p=[]
for seq in refine.splits.values():
    for tr,_ in seq:
        state={};pred=quality(tr,np.arange(len(y),len(refine.frame)),state)
        direct=expit(pred[:,2]);loaded=run_one(b,state)
        assert np.allclose(direct,loaded,atol=1e-12,rtol=0)
        states.append(state);p.append(direct)
dest=here/'model2.joblib'
joblib.dump(states,dest,compress=3)
frozen=np.mean([run_one(b,s) for s in joblib.load(dest)],axis=0)
sample=pd.read_csv(refine.data/'sample_submission.csv');assert sample.id.equals(b.id)
sample['spoiled']=frozen
csv=here/'B_2_quality.csv';sample.to_csv(csv,index=False)
(here/'2_snapshot.json').write_text(json.dumps(dict(csv_sha256=sha256(csv.read_bytes()).hexdigest(),model_sha256=sha256(dest.read_bytes()).hexdigest(),rows=len(b),max_diff=float(np.abs(np.mean(p,axis=0)-frozen).max())),indent=2))

from predict import *
from increment import combined
from hashlib import sha256
root=outdir.parents[3];a=audit.train;b=pd.read_csv(root/'data/5/test.csv')
s=fit(a,b,save_state=True);s['irt']=joblib.load(outdir.parents[1]/'top2/model5_irt.joblib')
joblib.dump(s,outdir/'model.joblib',compress=3)
p=infer(b,joblib.load(outdir/'model.joblib'))
direct=expit(combined(a,b)['new_views'])
assert np.allclose(p,direct,atol=1e-8,rtol=0)
sample=pd.read_csv(root/'data/5/sample_submission.csv');assert sample.id.equals(b.id);sample.fake=p
path=outdir/'B_5_crossed.csv';sample.to_csv(path,index=False)
(outdir/'snapshot.json').write_text(json.dumps(dict(rows=len(sample),csv_sha256=sha256(path.read_bytes()).hexdigest(),model_sha256=sha256((outdir/'model.joblib').read_bytes()).hexdigest(),max_abs_diff=float(abs(p-direct).max())),indent=2))

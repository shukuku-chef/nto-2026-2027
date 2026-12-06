"""One fixed fresh group holdout for the proposed 10% phrase blend."""
from graph import *
import phrase
from hashlib import sha256
sys.path.insert(0,str(cache));sys.path.insert(0,str(root/'work/C/10'));sys.path.insert(0,str(root/'work/C'))
from lexical import predict as fit_baseline
from sentence import base_scores
from topic_pair import fit as fit_pair,predict as pair_predict

a=pd.read_csv(root/'data/10/train.csv')
norm=a.text.fillna('').str.lower().str.replace(r'\W+','',regex=True)
tr,va=next(StratifiedGroupKFold(5,shuffle=True,random_state=60221).split(a,a.topic,norm))
aa,bb=a.iloc[tr],a.iloc[va]
assert set(norm.iloc[va]).isdisjoint(set(norm.iloc[tr]))
s=fit_baseline(aa,bb,return_state=True)
old=.65*base_scores(s,bb)+.35*pair_predict(fit_pair(aa),bb)
alt=phrase.predict(phrase.fit(aa),bb)
base=old.argmax(1)==bb.topic.to_numpy()
new=(.9*old+.1*alt).argmax(1)==bb.topic.to_numpy()
report=dict(n=len(bb),base_correct=int(base.sum()),new_correct=int(new.sum()),wins=int((new&~base).sum()),losses=int((~new&base).sum()),seed=60221,holdout_id_sha=sha256(bb.id.to_numpy().tobytes()).hexdigest())
(here/'fresh.json').write_text(json.dumps(report,indent=2));print(report)

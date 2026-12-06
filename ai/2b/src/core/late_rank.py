from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from scipy.special import logit
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'data'))
import score
tr,te=[pd.read_csv(root/'data'/f'{p}.csv',dtype=str,keep_default_na=False) for p in ('train','test')]
qs=pd.concat([tr,te],ignore_index=True)
c=np.load(root/'retrieval-candidates.npz');ix=c['idx'];prior=c['ranking']
extra=np.load(root/'late-features.npy')
x=np.concatenate([extra,np.expand_dims(prior,-1),np.expand_dims(np.argsort(np.argsort(-prior,axis=1),axis=1),-1)],axis=2)
ids=pd.read_parquet(root/'data/corpus.parquet',columns=['post_id']).post_id.to_numpy()
labels=np.zeros_like(prior,dtype=bool)
for i,r in enumerate(tr.itertuples()):labels[i]=np.isin(ids[ix[i]],[int(j) for j in r.evidence.split()])
groups=tr.merge(pd.read_csv(root/'data/train_groups.csv'),on='qid')['group']
new=np.zeros_like(prior)
def fit(train,valid):
    model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=12,l2_regularization=5,random_state=42)
    model.fit(x[train].reshape(-1,x.shape[-1]),labels[train].ravel())
    new[valid]=model.predict_proba(x[valid].reshape(-1,x.shape[-1]))[:,1].reshape(len(valid),-1)
for train,valid in GroupKFold(4).split(tr,groups=groups):fit(train,valid)
fit(np.arange(len(tr)),np.arange(len(tr),len(qs)))
gold=score.load_gold([str(root/'data/train.csv')])
base=pd.concat([pd.read_csv(root/f,dtype=str,keep_default_na=False) for f in ['hybrid-oof.csv','hybrid.csv']]).set_index('qid').loc[qs.qid].reset_index()
params=[0,.25,.5,.75,1];metrics=[];orders=[]
for w in params:
    s=w*logit(new.clip(1e-5,1-1e-5))+(1-w)*logit(prior.clip(1e-5,1-1e-5))
    order=ids[np.take_along_axis(ix,np.argsort(-s,axis=1)[:,:5],axis=1)]
    rows=[score.score_item(g,dict(answer=base.answer.iloc[i],evidence=order[i].tolist())) for i,g in enumerate(gold)]
    metrics.append(np.average([r['e'] for r in rows],weights=[r['w'] for r in rows]))
    orders.append(order)
    print(w,metrics[-1],score.total(rows))
base.evidence=[' '.join(map(str,v)) for v in orders[np.argmax(metrics)]]
base.iloc[:len(tr)].to_csv(root/'late-oof.csv',index=False)
base.iloc[len(tr):].to_csv(root/'late.csv',index=False)

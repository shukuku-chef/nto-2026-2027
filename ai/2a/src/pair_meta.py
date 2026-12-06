"""Cross-fit a node classifier using the joint-label distribution with neighbouring claims."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
import joblib

root=Path(__file__).resolve().parent
train,test,sample=[pd.read_csv(root/'data'/f'{n}.csv') for n in ('train','test','sample_submission')]
classes=np.array(['contradicted','not_stated','supported'])
y=pd.Categorical(train.label,categories=classes).codes
def probs(name):
    d=np.load(root/f'{name}-probs.npz')
    return np.vstack([d['train'],d['test']])
base=probs('bertmix-meta-frozen')
decoded=probs('paired')
pair=np.load(root/'pair-scores.npz')
joint=softmax(pair['logits'].reshape(-1,9),axis=1).reshape(-1,3,3)
nodes=[[] for _ in base]
for (i,j),table in zip(pair['edges'],joint):
    for a,b,p in [(i,j,table),(j,i,table.T)]:
        left,right=p.sum(1),p.sum(0)
        conditional=p/right.clip(1e-6)[None,:]
        peer=conditional@base[b]
        item=np.r_[p.flatten(),left,right,base[b],peer,np.dot(right,base[b]),p.max()]
        nodes[a].append(item)
width=23
features=[]
for i,incident in enumerate(nodes):
    if incident:
        x=np.asarray(incident)
        assert x.shape[1]==width
        summary=np.r_[x.mean(0),x.max(0),x[np.argmax(x[:,-2])]]
    else:summary=np.zeros(3*width)
    features.append(np.r_[base[i],decoded[i],len(incident),summary])
x=np.vstack(features)
n=len(train)
folds=StratifiedGroupKFold(5,shuffle=True,random_state=42)
oof=np.zeros_like(base[:n])
models=[]
for fit,held in folds.split(train,y,train.text):
    model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=8,min_samples_leaf=42,l2_regularization=7,random_state=42)
    model.fit(x[fit],y[fit]);models.append(model)
    oof[held]=model.predict_proba(x[held])
test_meta=np.mean([m.predict_proba(x[n:]) for m in models],axis=0)
def blend(a,b,w):
    return softmax(w*np.log(a+1e-10)+(1-w)*np.log(b+1e-10),axis=1)
weights=[0,.25,.5,.75,1.]
scores=[100*f1_score(y,blend(oof,decoded[:n],w).argmax(1),average='macro') for w in weights]
w=weights[np.argmax(scores)]
print('Meta weights and grouped OOF',dict(zip(weights,scores)),'selected',w)
p=blend(test_meta,decoded[n:],w)
np.savez(root/'paired-meta-probs.npz',train=blend(oof,decoded[:n],w),test=p)
test[['id']].assign(label=classes[p.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/'paired-meta.csv',index=False)
joblib.dump(models,root/'paired-meta-models.joblib',compress=3)

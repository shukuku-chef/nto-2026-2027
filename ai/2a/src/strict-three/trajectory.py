"""Calibrate the final posterior from changes across RuBERT epochs and ModernBERT input views."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

root=Path.cwd()
train,test,sample=[pd.read_csv(root/'data'/f'{p}.csv') for p in ('train','test','sample_submission')]
classes=np.array(['contradicted','not_stated','supported'])
y=pd.Categorical(train.label,categories=classes).codes
def design(bert,modern):
    def odds(p):
        logp=np.log(p[:,:,[1,2,0]].clip(1e-6))
        return logp-logp.mean(2,keepdims=True)
    b,m=odds(bert),odds(modern)
    return np.column_stack([b[0]-b[3],b[1]-b[3],b[2]-b[3],m[1]-m[0],m[2]-m[0],
                            b[3]-m[0],np.std(b,axis=0),np.std(m,axis=0)])
x=np.empty((len(train),24))
xt=[]
seen=np.zeros(len(train),bool)
for k in range(3):
    with np.load(root/f'paired-warm-fold-{k}.npz') as z:ix=z['held']
    with np.load(root/f'bert-cf-fold-{k}.npz') as b,np.load(root/f'modern-tta-fold-{k}.npz') as m:
        x[ix]=design(b['valid'],m['valid'])
        xt.append(design(b['test'],m['test']))
    assert not seen[ix].any()
    seen[ix]=True
assert seen.all() and np.isfinite(x).all()
with np.load(root/'paired-stack-probs.npz') as z:
    prior=np.log(z['train'].clip(1e-8))
    pt=np.log(z['test'].clip(1e-8))
def learn(fit):
    scaler=StandardScaler().fit(x[fit])
    xf=scaler.transform(x[fit]).clip(-4,4)
    hot=np.eye(3)[y[fit]]
    def objective(flat):
        w=flat.reshape(-1,3)
        z=prior[fit]+xf@w
        loss=(logsumexp(z,axis=1)-(z*hot).sum(1)).sum()
        return loss+48*(w*w).sum(),(xf.T@(softmax(z,axis=1)-hot)+96*w).ravel()
    opt=minimize(objective,np.zeros(x.shape[1]*3),jac=True,method='L-BFGS-B')
    if not opt.success:raise RuntimeError(opt.message)
    return scaler,opt.x.reshape(-1,3)
oof=np.zeros_like(prior)
for fit,held in StratifiedGroupKFold(5,shuffle=True,random_state=467).split(train,y,train.text):
    sc,w=learn(fit)
    oof[held]=softmax(prior[held]+sc.transform(x[held]).clip(-4,4)@w,axis=1)
sc,w=learn(np.arange(len(y)))
t=np.mean([softmax(pt+sc.transform(v).clip(-4,4)@w,axis=1) for v in xt],axis=0)
print('OOF',100*f1_score(y,oof.argmax(1),average='macro'))
np.savez(root/'trajectory-probs.npz',train=oof,test=t)
test[['id']].assign(label=classes[t.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/'trajectory.csv',index=False)

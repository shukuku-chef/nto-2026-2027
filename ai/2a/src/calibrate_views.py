"""Fit weights for evidence views using predictions from other held-out posts."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

root=Path(__file__).resolve().parent
with np.load(root/'strict-tta/modern-tta-views.npz') as data:
    views=data['train']
    test_views=data['test']
train=pd.read_csv(root/'data/train.csv')
test=pd.read_csv(root/'data/test.csv')
classes=['supported','contradicted','not_stated']
y=pd.Categorical(train.label,categories=classes).codes
def covariates(frame):
    length=frame.text.str.split().str.len()+frame.claim.str.split().str.len()
    return np.column_stack([np.ones(len(frame)),np.clip((length-85)/80,-1,2)])
x=covariates(train);xt=covariates(test)
prior=np.log([.5,.25,.25])
def mix(scores,features,theta):
    gate=softmax(features@theta.reshape(2,3)+prior,axis=1)
    return np.einsum('nv,vnc->nc',gate,scores)
pred=np.empty_like(views[0]);test_pred=[]
for fit,held in StratifiedGroupKFold(3,shuffle=True,random_state=42).split(train,y,train.text):
    correct=views[:,fit,y[fit]].T
    def objective(theta):
        gate=softmax(x[fit]@theta.reshape(2,3)+prior,axis=1)
        probability=(gate*correct).sum(1).clip(1e-8)
        loss=-np.log(probability).mean()+.003*(theta@theta)
        residual=gate-gate*correct/probability[:,None]
        gradient=x[fit].T@residual/len(fit)+.006*theta.reshape(2,3)
        return loss,gradient.ravel()
    opt=minimize(objective,np.zeros(6),jac=True,method='L-BFGS-B')
    assert opt.success
    pred[held]=mix(views[:,held],x[held],opt.x)
    test_pred.append(mix(test_views,xt,opt.x))
    print('short/long mixture',softmax(np.array([[1,-.5],[1,1.]])@opt.x.reshape(2,3)+prior,axis=1).round(3).tolist())
for name,scores in [('original',views[0]),('fixed',np.einsum('v,vnc->nc',[.5,.25,.25],views)),('fitted',pred)]:
    print(name,'macro-F1',100*f1_score(y,scores.argmax(1),average='macro'))
np.savez(root/'strict-tta/modern-tta-calibrated-probs.npz',train=pred,test=np.mean(test_pred,axis=0))

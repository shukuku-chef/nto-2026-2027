"""Choose labels maximizing the plug-in estimate of batch macro-F1 after cross-fitted calibration."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score

root=Path.cwd()
train,test,sample=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test','sample_submission')]
classes=np.array(['contradicted','not_stated','supported'])
y=pd.Categorical(train.label,categories=classes).codes
with np.load(root/'paired-stack-probs.npz') as z:
    logp=np.log(np.vstack((z['train'],z['test'])).clip(1e-9))
def calibrate(fit,held):
    l=logp[fit];hot=np.eye(3)[y[fit]]
    def obj(params):
        scale=np.exp(params[0])
        logits=scale*l+params[1:]
        err=softmax(logits,axis=1)-hot
        return ((logsumexp(logits,axis=1)-(hot*logits).sum(1)).sum()+8*(params@params),
                np.r_[(err*l).sum()*scale,err.sum(0)]+16*params)
    opt=minimize(obj,np.zeros(4),jac=True,method='L-BFGS-B')
    if not opt.success:raise RuntimeError(opt.message)
    return softmax(logp[held]*np.exp(opt.x[0])+opt.x[1:],axis=1)
def decide(q):
    label=q.argmax(1)
    tp=np.bincount(label,weights=q[np.arange(len(q)),label],minlength=3)
    den=q.sum(0)+np.bincount(label,minlength=3)
    order=np.random.default_rng(42).permutation(len(q))
    for _ in range(25):
        moves=0
        for i in order:
            old=label[i]
            tp[old]-=q[i,old];den[old]-=1
            new=np.argmax((tp+q[i])/(den+1)-tp/den)
            label[i]=new;tp[new]+=q[i,new];den[new]+=1
            moves+=int(new!=old)
        if not moves:break
    return label
pred=np.full(len(y),-1)
for fit,held in StratifiedGroupKFold(5,shuffle=True,random_state=334).split(train,y,train.text):
    pred[held]=decide(calibrate(fit,held))
print('OOF',100*f1_score(y,pred,average='macro'),'fixed/lost',
      sum((logp[:len(y)].argmax(1)!=y)&(pred==y)),sum((logp[:len(y)].argmax(1)==y)&(pred!=y)))
test_labels=decide(calibrate(np.arange(len(y)),np.arange(len(y),len(logp))))
print('test changes',sum(test_labels!=logp[len(y):].argmax(1)))
test[['id']].assign(label=classes[test_labels]).set_index('id').loc[sample.id].reset_index().to_csv(root/'expected-f1.csv',index=False)

"""Cross-fit a regularized probability blend by minimizing log loss on unseen posts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('models', nargs='+')
parser.add_argument('--output', required=True)
args = parser.parse_args()
train, test, sample = [pd.read_csv(root/'data'/f'{file}.csv') for file in ('train','test','sample_submission')]
classes = np.array(['contradicted','not_stated','supported'])
target = pd.Categorical(train.label,categories=classes).codes
arrays = []
for model in args.models:
    with np.load(root/f'{model}-probs.npz') as artifact:
        scores = np.vstack([artifact['train'],artifact['test']])
    if scores.shape != (len(train)+len(test),3) or not np.isfinite(scores).all() or (scores<0).any():
        raise ValueError(f'Invalid probabilities from {model}')
    logs = np.log(scores.clip(1e-8))
    arrays.append(logs-logs.mean(1,keepdims=True))
logs = np.stack(arrays,axis=1)
size = len(arrays)
prior = np.full(size,1/size)
def parameters(theta):
    weights = softmax(theta[:size])
    temperature = np.exp(theta[size])
    bias = theta[size+1:]
    return weights,temperature,bias
def logits(x,theta):
    w,s,b = parameters(theta)
    return s*(x*w[None,:,None]).sum(1)+b
def fit_weights(x,y):
    ix = np.arange(len(y))
    def loss(theta):
        w,s,b = parameters(theta)
        z = logits(x,theta)
        error = softmax(z,axis=1)
        error[ix,y] -= 1
        error /= len(y)
        weighted = np.einsum('nc,nmc->m',error,x)*s
        grad_w = weighted+.04*(w-prior)
        gradient = np.r_[w*(grad_w-np.dot(grad_w,w)),weighted@w+.02*theta[size],error.sum(0)+.05*b]
        value = np.mean(logsumexp(z,axis=1)-z[ix,y])+.02*np.sum((w-prior)**2)+.01*theta[size]**2+.025*np.sum(b**2)
        return value,gradient
    result = minimize(loss,np.zeros(size+4),jac=True,method='L-BFGS-B',options={'ftol':1e-11,'maxiter':150})
    if not result.success:raise RuntimeError(result.message)
    return result.x
held = np.zeros((len(train),3))
predictions = []
for fit, valid in StratifiedGroupKFold(5,shuffle=True,random_state=16).split(train,target,train.text):
    theta = fit_weights(logs[fit],target[fit])
    held[valid] = softmax(logits(logs[valid],theta),axis=1)
    predictions.append(softmax(logits(logs[len(train):],theta),axis=1))
    print('fold weights and scale',*(np.asarray(v).round(3) for v in parameters(theta)[:2]),flush=True)
test_p = np.mean(predictions,axis=0)
print('Grouped OOF',100*f1_score(target,held.argmax(1),average='macro'),flush=True)
np.savez(root/f'{args.output}-probs.npz',train=held,test=test_p)
test[['id']].assign(label=classes[test_p.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/f'{args.output}.csv',index=False)

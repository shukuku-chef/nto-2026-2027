"""Calibrate several separately trained NLI views before post-level decoding."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
import joblib

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--neural',nargs='+',required=True,help='Probability prefixes ordered supported, contradicted, not_stated')
parser.add_argument('--output',required=True)
args=parser.parse_args()
train,test=[pd.read_csv(root/'data'/f'{k}.csv') for k in ('train','test')]
classes=np.array(['contradicted','not_stated','supported']);y=pd.Categorical(train.label,categories=classes).codes
n=len(train)
def read(prefix):
    z=np.load(root/f'{prefix}-probs.npz')
    return np.vstack([z['train'],z['test']]).clip(1e-7)
neural=[read(k)[:,[1,2,0]] for k in args.neural]
h=np.load(root/'relation-scores.npz')
lex,exact=np.concatenate([h['oof'],h['test']],axis=1).clip(1e-7)
ps=neural+[lex,exact]
logs=np.stack([np.log(p)-np.log(p).mean(1,keepdims=True) for p in ps])
x=logs.transpose(1,0,2).reshape(len(train)+len(test),-1)
folds=StratifiedGroupKFold(5,shuffle=True,random_state=74)
oof=np.zeros((n,3));tests=[];models=[]
for fit,valid in folds.split(train,y,train.text):
    model=LogisticRegression(C=.15,max_iter=800,random_state=42).fit(x[fit],y[fit])
    oof[valid]=model.predict_proba(x[valid]);tests.append(model.predict_proba(x[n:]));models.append(model)
avg=np.mean(tests,0)
print('calibrated unary macro F1',100*f1_score(y,oof.argmax(1),average='macro'))
np.savez(root/f'{args.output}-scores.npz',oof=np.stack([oof,oof]),test=np.stack([avg,avg]),weights=.5)
# The downstream meta learner expects this separate encoder array in neural class order.
np.savez(root/f'{args.output}-neural-probs.npz',train=oof[:,[2,0,1]],test=avg[:,[2,0,1]])
joblib.dump(models,root/f'{args.output}-calibration.joblib',compress=3)

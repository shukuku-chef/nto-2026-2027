from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--encoder',default='bert')
parser.add_argument('--output',default='bertmix')
args=parser.parse_args()
pred=np.load(root/f'{args.encoder}-probs.npz')
stat=np.load(root/'relation-scores.npz')
# Reorder RuBERT outputs from [supported, contradicted, not_stated]
# into the alphabetical ordering used by the local scikit-learn models.
def blend(p):
    w=stat['weights']
    l=w*np.log(p[0]+1e-9)+(1-w)*np.log(p[1]+1e-9)
    s=np.exp(l-l.max(1,keepdims=True))
    return s/s.sum(1,keepdims=True)
a=blend(stat['oof']);b=pred['train'][:,[1,2,0]]
tgt=pd.read_csv(root/'data/train.csv').label
classes=np.array(['contradicted','not_stated','supported'])
weights=[0,.1,.2,.3,.4,.5]
def avg(x,z,w):
    return np.exp(w*np.log(x+1e-9)+(1-w)*np.log(z+1e-9))
scores=[100*f1_score(tgt,classes[avg(a,b,w).argmax(1)],average='macro') for w in weights]
print(dict(zip(weights,scores)))
w=weights[np.argmax(scores)]
np.savez(root/f'{args.output}-scores.npz',oof=np.array([a,b]),test=np.array([blend(stat['test']),pred['test'][:,[1,2,0]]]),weights=w)

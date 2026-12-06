"""Correct the relative odds of label pairs using held-post cloze predictions."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('baseline')
args = parser.parse_args()
train, test, sample = [pd.read_csv(root/'data'/f'{part}.csv') for part in ('train','test','sample_submission')]
frame = pd.concat([train, test], ignore_index=True)
classes = ['contradicted','not_stated','supported']
y = pd.Categorical(train.label, categories=classes).codes
baseline = np.load(root/f'{args.baseline}-probs.npz')
p = np.vstack((baseline['train'], baseline['test'])).clip(1e-7)
pairs = np.load(root/'cloze-scores.npz')
edge_prob = softmax(pairs['logits'],axis=1).clip(1e-7)
adjacency = {}
for (left,right), q in zip(pairs['edges'],edge_prob,strict=True):
    adjacency.setdefault(left,[]).append((right,q))
strengths = [0., .2, .4, .65, 1.]
output = np.zeros((len(strengths),len(frame),3))
for _, group in frame.groupby('text', sort=False):
    ids = group.index.to_numpy()
    position = {idx:k for k,idx in enumerate(ids)}
    states = np.array(list(product(range(3),repeat=len(ids))))
    unary = np.log(p[ids])[np.arange(len(ids)),states].sum(axis=1)
    correction = np.zeros_like(unary)
    for left in ids:
        for right,q in adjacency.get(left,[]):
            a,b = position[left],position[right]
            base = [p[left,2]*p[right,0],p[left,0]*p[right,2]]
            base.append(max(1e-7,1-sum(base)))
            outcome = np.select([(states[:,a]==2)&(states[:,b]==0),(states[:,a]==0)&(states[:,b]==2)],[0,1],2)
            correction += np.clip(np.log(q/base),-5,5)[outcome]
    for k,strength in enumerate(strengths):
        mass = softmax(unary + strength*correction)
        output[k,ids] = np.stack([mass @ (states==label) for label in range(3)],axis=1)
n = len(train)
held_prob = np.zeros_like(p[:n])
test_parts = []
for fit,held in StratifiedGroupKFold(5,shuffle=True,random_state=16).split(train,y,train.text):
    scores = [f1_score(y[fit],candidate[fit].argmax(1),average='macro') for candidate in output]
    best = np.argmax(scores)
    held_prob[held] = output[best,held]
    test_parts.append(output[best,n:])
    print('strength', strengths[best], flush=True)
test_prob = np.mean(test_parts,axis=0)
name = args.baseline+'-cloze'
print('OOF',100*f1_score(y,held_prob.argmax(1),average='macro'))
np.savez(root/f'{name}-probs.npz',train=held_prob,test=test_prob)
test[['id']].assign(label=np.array(classes)[test_prob.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/f'{name}.csv',index=False)

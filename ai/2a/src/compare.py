"""Paired uncertainty of macro-F1 gain when entire source posts are resampled."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('baseline')
parser.add_argument('candidate')
parser.add_argument('--mask',help='Optional boolean row mask for a prespecified sensitivity analysis')
args = parser.parse_args()
train = pd.read_csv(root / 'data/train.csv')
included = np.load(root / args.mask) if args.mask else np.ones(len(train),dtype=bool)
if included.shape!=(len(train),) or included.dtype!=bool or not included.any():raise ValueError('Invalid audit mask')
groups, _ = pd.factorize(train.text[included])
labels = ['contradicted', 'not_stated', 'supported']
truth = pd.Categorical(train.label[included], categories=labels).codes
bootstrap = np.random.default_rng(42).integers(groups.max()+1, size=(2000, groups.max()+1))

def estimates(name):
    pred = np.load(root / f'{name}-probs.npz')['train'][included].argmax(axis=1)
    matrices = np.bincount(groups*9+truth*3+pred,minlength=(groups.max()+1)*9).reshape(-1,3,3)
    def macro(cm):
        denominator = cm.sum(-1)+cm.sum(-2)
        return 100*np.mean(2*np.diagonal(cm,axis1=-2,axis2=-1)/np.maximum(1,denominator),axis=-1)
    values = np.concatenate([macro(matrices[part].sum(1)) for part in np.array_split(bootstrap,20)])
    return macro(matrices.sum(0)), values

old, old_sample = estimates(args.baseline)
new, new_sample = estimates(args.candidate)
print('Grouped OOF macro-F1', float(old), float(new))
print('Paired difference and 95% group bootstrap interval', float(new-old), np.percentile(new_sample-old_sample,[2.5,97.5]))

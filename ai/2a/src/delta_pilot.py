"""Check the utility and size of each compressed public checkpoint on training posts."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

root=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('kind',choices=['binary','search','answer']);args=p.parse_args()
tr=pd.read_csv(root/'data/train.csv')
x=np.load(root/(args.kind+'-signals.npy'))[:len(tr)]
if args.kind=='binary':
    print('entailment AUC',roc_auc_score(tr.label=='supported',x[:,1]-x[:,0]))
elif args.kind=='search':
    print('topic evidence AUC',roc_auc_score(tr.label!='not_stated',x[:,0]))
else:
    print('QA answerability AUC',roc_auc_score(tr.label!='not_stated',x[:,1]))
print('shape',x.shape,'valid',bool(np.isfinite(x).all()))

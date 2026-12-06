"""Average grouped-fold test predictions with a full-data fit while preserving the actual OOF predictions."""
import argparse
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('fold_model');p.add_argument('full_predictions');p.add_argument('output')
args=p.parse_args()
with np.load(root/(args.fold_model+'-probs.npz')) as base:
    oof=base['train'];old=base['test']
full=np.load(root/args.full_predictions)
if full.shape!=old.shape or full.shape[1]!=3:raise ValueError('Incompatible test predictions')
for a in [oof,old,full]:
    if not np.isfinite(a).all() or np.any(a<0) or not np.allclose(a.sum(1),1,atol=2e-5):raise ValueError('Invalid probability rows')
test=.5*old+.5*full
np.savez(root/(args.output+'-probs.npz'),train=oof,test=test)
print('Rows with a different raw label after adding full refit',int((old.argmax(1)!=test.argmax(1)).sum()),'of',len(test))

"""Preserve all 20 fold-specific transformations and both final classifiers."""
import json
import joblib
import refine
from sklearn.linear_model import LogisticRegression
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
ensemble=[]
for folds in refine.splits.values():
    for tr,_ in folds:
        state={}
        x,z,sm,inter=refine.design(tr,state)
        # Fit in the exact column layout used by each originally evaluated method.
        state['counts_model']=LogisticRegression(C=1,max_iter=1000).fit(x[tr],refine.y[tr])
        features=np.column_stack([x,.03*sm,.08*inter])
        state['v2_model']=LogisticRegression(C=1,max_iter=500).fit(features[tr],refine.y[tr])
        ensemble.append(state)
joblib.dump(ensemble,here/'models.joblib',compress=3)
(here/'model_config.json').write_text(json.dumps(dict(ensemble_size=20,confirmed_model='counts',local_candidate='v2',age_folds='3 stratified seeds 1723, 2011, 9871 and GroupKFold(storage_days)',temperature_reference=4,warm_term_at_inference=0,spline_weight=.03,interaction_weight=.08),indent=2))

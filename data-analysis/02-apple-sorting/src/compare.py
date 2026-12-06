"""Repeat the earlier counts-model evaluation protocol on the official data."""
import json
from solve import a,b,y,fit,root
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold,StratifiedKFold
cold=(a.temperature<=6)&(a.storage_days>=10)
def cell(df):
    return df.variety+'_'+(df.storage_days//10).astype(str)
ratio=cell(b).value_counts(normalize=True)/cell(a[cold]).value_counts(normalize=True)
weight=cell(a[cold]).map(ratio)
splits={str(i):StratifiedKFold(5,shuffle=True,random_state=i).split(a,y) for i in [1723,2011,9871]}
splits['by_day']=GroupKFold(5).split(a,y,a.storage_days)
previous=json.loads(open('/home/ig/nto/AD/author/output/counts_cv.json').read())
scores={}
for k,folds in splits.items():
    preds=np.empty(len(y))
    for tr,va in folds:
        preds[va]=fit(a.iloc[tr],a.iloc[va])[0]
    scores[k]={'new_weighted_auc':roc_auc_score(y[cold],preds[cold],sample_weight=weight),'old_weighted_auc':previous['cv'][k][previous['winner']][1]}
print(scores)
(root/'work/B/2/comparison.json').write_text(json.dumps(scores,indent=2))

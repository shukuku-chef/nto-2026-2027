from pathlib import Path
import json
import numpy as np
from scipy.stats import rankdata
from scipy.special import logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from mixture import mixture
from common import inputs
train,_,_=inputs(5)
from solve import models

def check():
    rows={}
    for seed in (17,707,1943):
        oof=np.zeros((len(train),2))
        for tr,va in StratifiedKFold(4,shuffle=True,random_state=seed).split(train,train.annotator_id+train.fake.astype(str)):
            a,b=train.iloc[tr],train.iloc[va]
            old=models(a,b)[1]; new=mixture(a,b,2)
            oof[va]=np.column_stack([rankdata(old)/len(old),rankdata(new)/len(new)])
        pred=np.column_stack([oof,oof.mean(1)])
        metric={}
        for group in sorted(train.annotator_id.unique()):
            idx=train.annotator_id==group
            y=train.loc[idx,'fake']
            if group=='A03': y=1-y
            metric[group]=[roc_auc_score(y,p[idx]) for p in pred.T]
        groups=[k for k in metric if k!='A07']
        metric['mean_nonrandom']=np.mean([metric[k] for k in groups],axis=0).tolist()
        idx=~train.annotator_id.isin(['A03','A07'])
        metric['ordinary_pooled']=[roc_auc_score(train.loc[idx,'fake'],p[idx]) for p in pred.T]
        print(seed,metric,flush=True)
        rows[str(seed)]=metric
    (Path(__file__).parent/'mixture_audit.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':check()

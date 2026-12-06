"""Score each fold only on validation texts absent from that fold's training sample."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from pu import ROOT,plans,fit,predict_parts

def norm(frame):
    return frame.text.fillna('').str.lower().str.replace(r'\W+','',regex=True)
if __name__=='__main__':
    root=Path(__file__).parent
    train=pd.read_csv(ROOT/'data/9/train.csv')
    audit={}
    for k,folds in plans(train).items():
        rows=[]
        for tr,va in folds:
            a=train.iloc[tr].copy();b=train.iloc[va].copy()
            if k=='thinned':
                rng=np.random.default_rng(7571)
                selected=a.channel.isin(sorted(a.channel.unique())[::2])
                a.loc[selected&(a.is_ad==1)&(rng.random(len(a))<.60),'is_ad']=0
            unseen=~norm(b).isin(norm(a))
            if unseen.all():
                # Для этих фолдов метрика на новых текстах тождественна полной.
                full=json.loads((root/'pu_audit.json').read_text())['metrics'][k]
                scores={n:v[len(rows)] for n,v in full.items()}
            else:
                model,_=fit(a,b)
                predictions=predict_parts(model,b)
                scores={n:roc_auc_score(b.loc[unseen,'is_ad'],v[unseen]) for n,v in predictions.items()}
                del model
            rows.append({'validation':len(b),'unseen':int(unseen.sum()),'scores':scores})
            print(k,len(rows),rows[-1],flush=True)
        audit[k]=rows
        (root/'pu_unique_audit.json').write_text(json.dumps(audit,indent=2))

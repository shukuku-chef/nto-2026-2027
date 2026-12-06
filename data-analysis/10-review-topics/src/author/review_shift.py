"""Check train/test separability without supervised expert predictions or review IDs."""
import json
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from reviews_stack import inputs,OUT,CACHE

if __name__=='__main__':
    tr,te,_=inputs(10);n=len(tr);df=pd.concat([tr,te],ignore_index=True)
    metadata=np.column_stack([df.rating,np.log1p(df.text.str.len()),np.log1p(df.text.str.split().str.len()),df.text.str.count('!'),df.text.str.count(r'\?')])
    rubrics=df.rubrics.fillna('').str.get_dummies(sep=';');r=rubrics.loc[:,rubrics.sum(0)>=30].to_numpy()
    emb=np.load(CACHE/'emb_bgem3.npy')
    x=np.column_stack([metadata,r,emb]);domain=(np.arange(len(df))>=n).astype(int)
    oof=np.zeros(len(df))
    for a,b in StratifiedKFold(5,shuffle=True,random_state=6629).split(df,domain):
        m=make_pipeline(StandardScaler(),LogisticRegression(C=.0003,max_iter=1500)).fit(x[a],domain[a])
        oof[b]=m.predict_proba(x[b])[:,1]
    # ROC-AUC and bootstrap only diagnose observable shift; they do not prove identical labels.
    rng=np.random.default_rng(101)
    boot=[]
    for _ in range(300):
        ix=rng.choice(len(df),len(df));boot.append(roc_auc_score(domain[ix],oof[ix]))
    result=dict(domain_auc=roc_auc_score(domain,oof),conditional_boot_ci=np.quantile(boot,[.025,.975]).tolist(),
                train_mean_length=df.text.iloc[:n].str.len().mean(),test_mean_length=df.text.iloc[n:].str.len().mean())
    (OUT/'review_shift.json').write_text(json.dumps(result,indent=2));print(result)

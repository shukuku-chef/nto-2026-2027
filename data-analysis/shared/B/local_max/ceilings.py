"""Small-sample accuracy and ambiguity stress tests for receipts and tickets."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='2'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import StratifiedKFold,StratifiedGroupKFold
here=Path(__file__).resolve().parent
root=here.parents[2]
def receipts():
    a=pd.read_csv(root/'data/6/labeled.csv')
    saved=np.load(here.parent/'6/model.npz',allow_pickle=False)
    vec=CountVectorizer(vocabulary=saved['vocabulary'].tolist())
    raw=vec.transform(a['items'])
    n=len(a);y=a.customer_type.to_numpy()
    scores={}
    for duplicate in [True,False]:
        for keep in [1.,.75,.5]:
            # Thinning only the held-out input tests missing items. Fold mappings see intact training receipts.
            runs=[]
            for rep in range(1 if keep==1 else 12):
                rng=np.random.default_rng(2027+rep)
                observed=raw.copy()
                if keep<1:
                    observed.data=rng.binomial(observed.data,keep)
                if not duplicate:
                    observed.data=(observed.data>0).astype(int)
                correct=0
                for tr,va in StratifiedKFold(5,shuffle=True,random_state=42).split(y,y):
                    ll=raw[tr]@saved['theta']+saved['prior']
                    src,dst=linear_sum_assignment(-(ll.T@np.eye(10)[y[tr]]))
                    mapping=np.zeros(10,int);mapping[src]=dst
                    p=mapping[(observed[va]@saved['theta']+saved['prior']).argmax(1)]
                    correct+=int((p==y[va]).sum())
                runs.append(correct/n)
            scores[f'counts={duplicate},keep={keep}']=np.mean(runs)
    return dict(accuracy=scores,wilson95=binomtest(50,50).proportion_ci(method='wilson')._asdict())
def tickets():
    a=pd.read_csv(root/'data/8/train.csv');scores=np.load(next((here.parent/'8').glob('cache_train_*.npy')))
    mask=np.abs(scores-a.score.to_numpy()[:,None])<=.0005005
    fields=['product','city','plan','channel','tenure_months','prev_tickets']
    group=pd.util.hash_pandas_object(a[fields],index=False)
    out={}
    for seed in [42,710,1937]:
        answers={k:np.zeros(len(a),int) for k in ['product','shrunk','collision_prior']}
        for tr,va in StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(a,a.issue_code,group):
            target=a.issue_code.iloc[tr].to_numpy()
            freq=np.bincount(target,minlength=10)+1
            base=pd.crosstab(a['product'].iloc[tr],target).reindex(columns=range(10),fill_value=0)
            product=base.reindex(a['product'].iloc[va]).to_numpy()+1
            rare=mask[tr].sum(1)>1
            c=np.bincount(target[rare],minlength=10)+12
            exposure=mask[tr][rare].sum(0)+24
            weights={'product':product,'shrunk':product+100*freq/freq.sum(),'collision_prior':(c/exposure)[None,:]*(product+100)}
            for k,v in weights.items():
                answers[k][va]=np.where(mask[va],v,-np.inf).argmax(1)
        out[str(seed)]={k:dict(correct=int((v==a.issue_code).sum()),accuracy=float((v==a.issue_code).mean()),
                              wins=int(((v==a.issue_code)&(answers['product']!=a.issue_code)).sum()),
                              losses=int(((v!=a.issue_code)&(answers['product']==a.issue_code)).sum())) for k,v in answers.items()}
    return dict(grouped=out,ambiguous=int((mask.sum(1)>1).sum()),unique_only=float((mask.sum(1)==1).mean()))
if __name__=='__main__':
    report={'6':receipts(),'8':tickets()}
    (here/'ceilings.json').write_text(json.dumps(report,indent=2))
    print(report)

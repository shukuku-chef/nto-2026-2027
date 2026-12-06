"""Measure fit stability of receipt clustering and floating-point sensitivity of score inversion."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='2'
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.optimize import linear_sum_assignment
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import StratifiedKFold
here=Path(__file__).resolve().parent
root=here.parents[2]
def receipts():
    m=np.load(here.parent/'6/model.npz',allow_pickle=False)
    v=CountVectorizer(vocabulary=m['vocabulary'].tolist())
    unl,lab,test=[pd.read_csv(root/f'data/6/{name}.csv') for name in ['unlabeled','labeled','test']]
    u,l,t=[v.transform(a['items']) for a in [unl,lab,test]]
    resp=softmax(u@m['theta']+m['prior'],axis=1)
    original=m['mapping'][(t@m['theta']+m['prior']).argmax(1)]
    background=(np.asarray(u.sum(0)).ravel()+1)/(u.sum()+u.shape[1])
    y=lab.customer_type.to_numpy()
    oof=[];changed=[];preds=[]
    for seed in range(12):
        # Parametric-count uncertainty is approximated by a weighted refit around the established optimum.
        boot=np.random.default_rng(18000+seed).poisson(1,len(unl))
        post=resp
        for _ in range(4):
            w=post*boot[:,None];counts=u.T@w+100*background[:,None]
            theta=np.log(counts/counts.sum(0));prior=np.log(w.sum(0)/w.sum())
            post=softmax(u@theta+prior,axis=1)
        def pred(tr,x):
            i,j=linear_sum_assignment(-((l[tr]@theta+prior).T@np.eye(10)[y[tr]]))
            h=np.zeros(10,int);h[i]=j
            return h[(x@theta+prior).argmax(1)]
        p=pred(np.arange(len(y)),t)
        cv=np.zeros(len(y),int)
        for tr,va in StratifiedKFold(5,shuffle=True,random_state=42).split(y,y):
            cv[va]=pred(tr,l[va])
        changed.append(int((p!=original).sum()));oof.append(int((y==cv).sum()))
        preds.append(p)
    mat=np.array(preds)
    vote=np.stack([(mat==c).sum(0) for c in range(10)]).argmax(0)
    return dict(correct_oof=oof,test_changes=changed,ensemble_changes=int((vote!=original).sum()),ever_changed=int((mat!=original).any(0).sum()))
def tickets():
    results={}
    train=pd.read_csv(root/'data/8/train.csv')
    for name in ['train','test']:
        frame=pd.read_csv(root/f'data/8/{name}.csv')
        v=np.load(next((here.parent/'8').glob(f'cache_{name}_*.npy')))
        errors=np.abs(v-frame.score.to_numpy()[:,None])
        out={}
        for extra in [-1e-6,0,5e-7,1e-6,1e-5]:
            mask=errors<=.0005+extra
            row=dict(ambiguous=int((mask.sum(1)>1).sum()),no_candidate=int((mask.sum(1)==0).sum()),mask_changes=int(((errors<=.0005005)!=mask).any(1).sum()))
            if name=='train':
                row['truth_excluded']=int((~mask[np.arange(len(frame)),frame.issue_code]).sum())
            out[str(extra)]=row
        results[name]=out
    return results
if __name__=='__main__':
    out=dict(receipts=receipts(),tickets=tickets())
    (here/'6_8.json').write_text(json.dumps(out,indent=2))
    print(out)

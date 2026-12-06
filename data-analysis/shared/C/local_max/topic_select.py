"""Pick by two CV protocols, check once on ID holdout, serialize only if it passes."""
from pathlib import Path
import sys,json,hashlib
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent));sys.path.insert(0,str(D.parent/'10'))
import numpy as np
import pandas as pd
import joblib
import torch
from common import inputs
from lexical import predict as fit_baseline
from sentence import base_scores
from topic_neural import fit as fit_neural,predict as neural_scores
from topic_pair import fit as fit_pair,predict as pair_scores
torch.set_num_threads(1)
weights={'baseline':(1,0,0),'neural blend':(.70,.30,0),'pair blend':(.65,0,.35),'joint blend':(.52,.18,.30)}
def mixture(parts,weight):
    present=[w*(s-s.mean(axis=1,keepdims=True)) for w,s in zip(weight,parts) if w]
    return np.sum(present,axis=0).argmax(1)
def predict(state,df):
    w=state['weights']
    scores=[base_scores(state['baseline'],df),neural_scores(state['neural'],df) if w[1] else None,
            pair_scores(state['pairs'],df) if w[2] else None]
    return mixture(scores,w)
def main():
    report={}
    for mode,n in [('group',4),('history',5),('id_holdout',1)]:
        rows=[]
        for i in range(n):
            x=np.load(D/f'10_{mode}_{i}.npz');p=np.load(D/f'pair_{mode}_{i}.npz')
            assert np.array_equal(x['id'],p['id'])
            parts=[x['old'],x['new'],p['pair']]
            row={k:float(np.mean(mixture(parts,w)==x['y'])) for k,w in weights.items()}
            row['neural only']=float(np.mean(parts[1].argmax(1)==x['y']))
            row['pair only']=float(np.mean(parts[2].argmax(1)==x['y']))
            rows.append(row)
        report[mode]=rows
    eligible=[]
    for name in list(weights)[1:]:
        gains=[np.array([r[name]-r['baseline'] for r in report[k]]) for k in ['group','history']]
        if all(g.mean()>=.002 and (g>0).sum()>len(g)/2 for g in gains):
            eligible.append((np.mean([g.mean() for g in gains]),name))
    chosen=max(eligible)[1] if eligible else 'baseline'
    if report['id_holdout'][0][chosen]<report['id_holdout'][0]['baseline']:chosen='baseline'
    (D/'10_selection.json').write_text(json.dumps({'folds':report,'chosen':chosen},indent=2))
    print(chosen,{k:{n:np.mean([r[n] for r in rows]) for n in weights} for k,rows in report.items()},flush=True)
    if chosen=='baseline':return
    a,b,_=inputs(10);w=weights[chosen]
    state={'weights':w,'name':chosen,'baseline':fit_baseline(a,b,return_state=True),
           'neural':fit_neural(a) if w[1] else None,'pairs':fit_pair(a) if w[2] else None}
    joblib.dump(state,D/'10_model.joblib',compress=3)
    pred=predict(state,b)
    assert np.array_equal(pred,predict(joblib.load(D/'10_model.joblib'),b))
    pd.DataFrame({'id':b.id,'topic':pred}).to_csv(D/'10.csv',index=False)
if __name__=='__main__':main()

"""Resample complete channels jointly across OOF folds; retain paired model scores."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
D=Path(__file__).parent

def auc_engine(frame,col):
    # Precompute tie groups; each draw only changes sample weights.
    s=frame[col].to_numpy(); order=np.argsort(s,kind='stable')
    starts=np.r_[0,np.flatnonzero(s[order][1:]!=s[order][:-1])+1]
    y=frame.label.to_numpy()[order];g=frame.channel_code.to_numpy()[order]
    def run(w):
        p=np.add.reduceat(w[g]*y,starts);n=np.add.reduceat(w[g]*(1-y),starts)
        return np.sum(p*(np.cumsum(n)-.5*n))/(p.sum()*n.sum())
    return run
def evaluate(candidate,seed=91273,draws=2000):
    frames=[pd.read_csv(D/f'oof_original_{i}.csv') for i in range(3)]
    channels=sorted(set().union(*[set(f.channel) for f in frames])); mapping={c:i for i,c in enumerate(channels)}
    labels=['v2','campaign','no_time',candidate];labels=list(dict.fromkeys(labels))
    engines=[]
    for f in frames:
        f['channel_code']=f.channel.map(mapping)
        engines.append([auc_engine(f,k) for k in labels])
    rng=np.random.default_rng(seed);result=[]
    for _ in range(draws):
        w=rng.multinomial(len(channels),np.full(len(channels),1/len(channels)))
        result.append(np.mean([[f(w) for f in v] for v in engines],axis=0))
    arr=np.array(result);delta={}
    for k in labels[:-1]:
        diff=arr[:,-1]-arr[:,labels.index(k)]
        delta[k]=dict(auc_quantiles=np.quantile(diff,[.025,.5,.975]).tolist(),positive_fraction=float(np.mean(diff>0)),
                      probability_gain_2_95_from_v2=float(np.mean(diff>2.95*.55/100)) if k=='v2' else None)
    return dict(seed=seed,draws=draws,channels=len(channels),candidate=candidate,deltas=delta)
if __name__=='__main__':
    choice=json.loads((D/'final_selection.json').read_text())['choice']
    (D/'bootstrap.json').write_text(json.dumps(evaluate(choice),indent=2))

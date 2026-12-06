import os,sys,json
from pathlib import Path
D=Path(__file__).resolve().parent
os.environ.update(TMPDIR=str(D/'tmp'),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from union import posterior_union

def assess():
    cells={};data={}
    for split in ['random','future']:
        for k in ['native','direct','natural']:
            key=split+'_'+k
            if not (D/f'{key}.json').exists():continue
            meta=json.loads((D/f'{key}.json').read_text());df=pd.read_csv(D/f'{key}.csv')
            df['union']=posterior_union(df.v3,df.semantic,df.propensity,meta['train_positive_after']/meta['n_train'])
            masks={'all':np.ones(len(df),bool),'unique':df.unique,'hidden':df.type_at_risk&((df.truth==0)|df.masked_positive) if k!='natural' else np.ones(len(df),bool)}
            scores={m:{v:roc_auc_score(df.truth[keep],df[v][keep]) for v in ['v3','candidate','union','semantic']} for m,keep in masks.items()}
            cells[key]=dict(meta=meta,scores=scores);data[key]=df
    return cells,data

def bootstrap(data,name):
    rng=np.random.default_rng(81462);chs=sorted(set.union(*[set(df.channel) for df in data.values()]));idx={c:i for i,c in enumerate(chs)}
    engines=[]
    for k,df in data.items():
        if k.endswith('natural'):continue
        row=[]
        for col in ['v3',name]:
            s=df[col].to_numpy(); order=np.argsort(s,kind='stable')
            starts=np.r_[0,np.flatnonzero(s[order][1:]!=s[order][:-1])+1]
            y=df.truth.to_numpy()[order];g=df.channel.map(idx).to_numpy()[order]
            row.append((starts,y,g))
        engines.append(row)
    result=[]
    for _ in range(1500):
        weights=rng.multinomial(len(chs),np.full(len(chs),1/len(chs)));delta=[]
        for pair in engines:
            vals=[]
            for starts,y,g in pair:
                p=np.add.reduceat(weights[g]*y,starts);n=np.add.reduceat(weights[g]*(1-y),starts)
                vals.append(np.sum(p*(np.cumsum(n)-.5*n))/(p.sum()*n.sum()))
            delta.append(vals[1]-vals[0])
        result.append(np.mean(delta))
    return np.quantile(result,[.025,.5,.975]).tolist()

def evaluate():
    cells,data=assess()
    summary={'cells':cells,'status':'running'}
    if len(cells)==6:
        eligible=[];audits={}
        for candidate in ['candidate','union']:
            def diff(s,k,m):
                vals=cells[s+'_'+k]['scores'][m];return vals[candidate]-vals['v3']
            thetypes={k:[diff(s,k,'all') for s in ['random','future']] for k in ['native','direct']}
            matched=[diff(s,k,'hidden') for s in ['random','future'] for k in ['native','direct']]
            guard=[diff(s,'natural','all') for s in ['random','future']]
            ci=bootstrap(data,candidate)
            pass_=all(min(g)>0 and np.mean(g)>=.003 for g in thetypes.values()) and sum(x>0 for x in matched)>=3 and min(guard)>=-.006 and ci[0]>0
            audits[candidate]=dict(gain_by_type=thetypes,matched_gains=matched,natural_guard=guard,bootstrap=ci,passed=bool(pass_))
            if pass_:eligible.append((min(np.mean(v) for v in thetypes.values()),candidate))
        summary.update(audits=audits,status='requires_fresh_holdout' if eligible else 'rejected',chosen=max(eligible)[1] if eligible else None)
    (D/'summary.json').write_text(json.dumps(summary,indent=2))
    print(summary['status'],{k:{m:round(v['scores']['all'][m]-v['scores']['all']['v3'],5) for m in ['candidate','union']} for k,v in cells.items()})
    return summary
if __name__=='__main__':evaluate()

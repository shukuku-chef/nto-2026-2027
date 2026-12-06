"""Cross-fit an answer selector over the reader's option scores, numerical ranks and agreement."""
import argparse
from pathlib import Path
import sys,json,re
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from scipy.special import softmax
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'data'));import score
parser=argparse.ArgumentParser()
parser.add_argument('--scores',type=Path,required=True)
parser.add_argument('--retrieval-dir',type=Path,default=root/'colab')
parser.add_argument('--retrieval',default='hybrid')
args=parser.parse_args()
def read(p):return pd.read_csv(p,dtype=str,keep_default_na=False)
tr,te=[read(root/'data'/f'{p}.csv') for p in ('train','test')]
qs=pd.concat([tr,te],ignore_index=True);n=len(tr)
rr=pd.concat([read(args.retrieval_dir/(args.retrieval+ext)) for ext in ('-oof.csv','.csv')]).set_index('qid').loc[qs.qid].reset_index()
scores={r['qid']:r for r in map(json.loads,args.scores.read_text().splitlines())}
if len(scores)!=len(qs):raise ValueError(f'Incomplete option scores: {len(scores)}/{len(qs)}')
qformats=['number','date','choice','status','yesno'];special=['no_info','promised','done','postponed','cancelled','yes','no','a','b','c','d']
gold={g['id']:g for g in score.load_gold([str(root/'data/train.csv')])}
xs=[];ys=[];raw=[];vals=[]
for i,r in enumerate(qs.itertuples()):
    rec=scores[r.qid];options=rec['values'];val=np.asarray(rec['scores']).T
    avg=val.mean(1);ranks=np.argsort(np.argsort(-val,axis=0),axis=0)
    ps=softmax(val,axis=0);pred=avg.argmax()
    rows=[]
    for k,a in enumerate(options):
        numeric=bool(re.fullmatch(r'-?\d+(?:\.\d+)?',a))
        rows.append([*val[k],avg[k],abs(val[k,0]-val[k,1]),*ranks[k],*ps[k],avg.max()-avg[k],
                     k,k/max(1,len(options)),len(options),a==rr.answer.iloc[i],numeric,
                     np.log1p(abs(float(a))) if numeric else 0,len(a),len(r.question),
                     *[int(r.answer_format==f) for f in qformats],*[int(a==v) for v in special]])
    xs.append(np.asarray(rows));vals.append(options);raw.append(ps.mean(1))
    if i<n:
        g,_=score.norm(r.answer,r.answer_format)
        ys.append(np.asarray([score.correct(score.norm(a,r.answer_format)[0],g,r.answer_format) for a in options]))
groups=tr.merge(read(root/'data/train_groups.csv'),on='qid')['group']
learned=[None]*len(qs)
def model(fit,held,final=False):
    x=np.vstack([xs[i] for i in fit]);y=np.concatenate([ys[i] for i in fit])
    w=np.concatenate([np.full(len(xs[i]),np.sqrt(gold[qs.qid.iloc[i]]['_w'])/np.sqrt(len(xs[i]))) for i in fit])
    m=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=9,l2_regularization=6,min_samples_leaf=30,random_state=42).fit(x,y,sample_weight=w)
    if final:joblib.dump(m,root/'choice-calibrator.joblib',compress=3)
    probs=m.predict_proba(np.vstack([xs[i] for i in held]))[:,1]
    for i,v in zip(held,np.split(probs,np.cumsum([len(xs[i]) for i in held])[:-1])):learned[i]=v
folds=list(GroupKFold(4).split(tr,groups=groups))
for fit,held in folds:model(fit,held)
model(np.arange(n),np.arange(n,len(qs)),True)
def answers(w):
    return [opts[int(np.argmax((1-w)*np.log(pr.clip(1e-7))+w*np.log(cal.clip(1e-7))))] for opts,pr,cal in zip(vals,raw,learned)]
weights=[0,.5,.8,1]
choices=[answers(w) for w in weights]
metrics=[]
for a in choices:
    rows=[score.score_item(gold[r.qid],{'answer':a[i],'evidence':r.evidence.split()}) for i,r in enumerate(rr.iloc[:n].itertuples())]
    metrics.append(np.array([r['s'] for r in rows]))
metrics=np.array(metrics);w=np.array([gold[k]['_w'] for k in tr.qid])
oof=rr.iloc[:n].copy();picked=[]
for fit,held in folds:
    k=np.average(metrics[:,fit],axis=1,weights=w[fit]).argmax();picked.append(k)
    oof.iloc[held,oof.columns.get_loc('answer')]=np.array(choices[k])[held]
k=np.argmax(np.average(metrics,axis=1,weights=w))
out=rr.iloc[n:].copy();out['answer']=choices[k][n:]
oof.to_csv(root/'option-reader-oof.csv',index=False);out.to_csv(root/'option-reader.csv',index=False)
result=[score.score_item(gold[r.qid],{'answer':r.answer,'evidence':r.evidence.split()}) for r in oof.itertuples()]
print('raw to learned',100*np.average(metrics,axis=1,weights=w),'held selection',score.total(result),'weights by fold',[weights[k] for k in picked],flush=True)

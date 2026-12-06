"""Combine retrievers on the same dated archive; select ranks using held-out stories."""
import argparse,sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'data'));import score
parser=argparse.ArgumentParser()
parser.add_argument('--base',type=Path,required=True)
parser.add_argument('--new',type=Path,required=True)
parser.add_argument('--answers',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
def read(base,train):
    p=base.with_name(base.stem+('-oof' if train else '')+'.csv')
    return pd.read_csv(p,dtype=str,keep_default_na=False).set_index('qid')
def mix(left,right,w):
    s={}
    for ids,weight in ((left,1-w),(right,w)):
        for rank,j in enumerate(ids.split()):
            s[j]=s.get(j,0)+weight/(1.5+rank)
    return ' '.join(sorted(s,key=lambda j:-s[j])[:5])
g={x['id']:x for x in score.load_gold([str(root/'data/train.csv')])}
a,b=read(args.base,True),read(args.new,True)
b=b.loc[a.index]
weights=np.arange(0,1.01,.1)
candidates=[[mix(x,z,w) for x,z in zip(a.evidence,b.evidence)] for w in weights]
sw=np.array([g[qid]['_w'] for qid in a.index])
ap=np.asarray([[score.ap5(list(map(int,ev.split())),g[k]['_G']) if g[k]['_G'] else 0.
    for k,ev in zip(a.index,evs)] for evs in candidates])
group=pd.read_csv(root/'data/train_groups.csv',dtype=str).set_index('qid').loc[a.index,'group']
oof=pd.Series(index=a.index,dtype=object);selected=[]
for fit,held in GroupKFold(4).split(a,groups=group):
    k=np.argmax(np.average(ap[:,fit],axis=1,weights=sw[fit]))
    oof.iloc[held]=np.array(candidates[k])[held];selected.append(weights[k])
w=float(np.mean(selected))
res=read(args.answers,True)
res.evidence=oof.loc[res.index]
result=[score.score_item(g[k],{'answer':r.answer,'evidence':r.evidence.split()}) for k,r in res.iterrows()]
print('held rank weights',selected,'answer rows',len(res),'AP and score',np.average([r['e'] for r in result],weights=[r['w'] for r in result]),score.total(result),flush=True)
res.to_csv(args.output.with_name(args.output.stem+'-oof.csv'))
a,b,res=read(args.base,False),read(args.new,False),read(args.answers,False)
res.evidence=[mix(x,z,w) for x,z in zip(a.loc[res.index,'evidence'],b.loc[res.index,'evidence'])]
res.to_csv(args.output)

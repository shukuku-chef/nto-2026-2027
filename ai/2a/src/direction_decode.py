"""Change only the odds of the two opposite truth assignments in confusing pairs."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,softmax
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

root=Path(__file__).resolve().parent
parser=ArgumentParser();parser.add_argument('baseline');parser.add_argument('expert',choices=['cloze','pair','rank','t5-choice']);parser.add_argument('--output',required=True);parser.add_argument('--opposition-only',action='store_true');a=parser.parse_args()
tr,te,sample=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test','sample_submission')]
df=pd.concat([tr,te],ignore_index=True);n=len(tr);cls=np.array(['contradicted','not_stated','supported']);y=pd.Categorical(tr.label,categories=cls).codes
raw=np.load(root/f'{a.baseline}-probs.npz');base=np.vstack([raw['train'],raw['test']]).clip(1e-7)
edge=np.load(root/f'{a.expert}-scores.npz');values=edge['logits']
if a.opposition_only:
    if a.expert=='cloze':logodds=1-softmax(values,axis=1)[:,2]
    elif a.expert=='pair':
        joint=softmax(values.reshape(-1,9),axis=1).reshape(-1,3,3)
        logodds=joint[:,2,0]+joint[:,0,2]
    else:raise ValueError('Rank expert predicts direction only')
elif a.expert=='pair':logodds=values[:,2,0]-values[:,0,2]
elif a.expert=='cloze':logodds=values[:,0]-values[:,1]
else:logodds=values.ravel()
adj={}
for (i,j),v in zip(edge['edges'],logodds):adj.setdefault(i,[]).append((j,float(v)))
grid=np.array([0.,.25,.5,.8,1.15])
out=np.zeros((len(grid),len(df),3))
correct=[];old=[]
for _,g in df.groupby('text',sort=False):
    ids=g.index.to_numpy();pos={i:k for k,i in enumerate(ids)}
    states=np.array(list(product(range(3),repeat=len(ids))))
    prior=np.log(base[ids])[np.arange(len(ids)),states].sum(1)
    update=np.zeros_like(prior)
    for i in ids:
        for j,odd in adj.get(i,[]):
            denom=base[i,2]*base[j,0]+base[i,0]*base[j,2]
            if a.opposition_only:
                old_p=np.clip(denom,1e-5,1-1e-5);new_p=np.clip(odd,1e-5,1-1e-5)
                li,lj=states[:,pos[i]],states[:,pos[j]]
                opposite=((li==2)&(lj==0))|((li==0)&(lj==2))
                update+=np.where(opposite,np.log(new_p/old_p),np.log((1-new_p)/(1-old_p)))
                if i<n:
                    correct.append((new_p>.5)==bool({y[i],y[j]}=={0,2}))
                    old.append((old_p>.5)==bool({y[i],y[j]}=={0,2}))
                continue
            previous=(base[i,2]*base[j,0]/denom).clip(1e-6,1-1e-6)
            new=expit(odd).clip(1e-6,1-1e-6)
            left=states[:,pos[i]];right=states[:,pos[j]]
            update+=np.where((left==2)&(right==0),np.log(new/previous),np.where((left==0)&(right==2),np.log((1-new)/(1-previous)),0))
            if i<n and {y[i],y[j]}=={0,2}:
                correct.append((new>.5)==(y[i]==2));old.append((previous>.5)==(y[i]==2))
    for k,weight in enumerate(grid):
        z=softmax(prior+weight*update)
        out[k,ids]=np.column_stack([z@(states==v) for v in range(3)])
weights=[];oof=np.zeros_like(base[:n]);test=[]
for fit,held in StratifiedGroupKFold(5,shuffle=True,random_state=166).split(tr,y,tr.text):
    idx=max(range(len(grid)),key=lambda j:f1_score(y[fit],out[j,fit].argmax(1),average='macro'))
    oof[held]=out[idx,held];test.append(out[idx,n:]);weights.append(grid[idx])
pred=np.mean(test,axis=0)
print('Pair membership accuracy' if a.opposition_only else 'Oracle direction accuracy',len(old),np.mean(old),np.mean(correct),'OOF',100*f1_score(y,oof.argmax(1),average='macro'),'strengths',weights)
np.savez(root/f'{a.output}-probs.npz',train=oof,test=pred)
te[['id']].assign(label=cls[pred.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/f'{a.output}.csv',index=False)

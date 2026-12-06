"""Infer labels jointly using calibrated evidence that two claims entail or contradict each other."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
root=Path(__file__).resolve().parent
parser=ArgumentParser();parser.add_argument('baseline');parser.add_argument('--relations',default='claim-relations.npz');parser.add_argument('--output',default='relation-factor');a=parser.parse_args()
tr,te,sample=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test','sample_submission')]
df=pd.concat([tr,te],ignore_index=True);n=len(tr);labels=np.array(['contradicted','not_stated','supported']);y=pd.Categorical(tr.label,categories=labels).codes.astype(int)
archive=np.load(root/a.relations);edges=archive['edges'];logits=archive['logits'].reshape(len(edges),2,-1);lex=archive['lex']
d=np.load(root/(a.baseline+'-probs.npz'));base=np.vstack((d['train'],d['test'])).clip(1e-7)
left=edges[:,0];right=edges[:,1]
def features(side):
    first,second=(left,right) if not side else (right,left)
    return np.column_stack([lex[:,side],logits[:,side],logits[:,1-side],logits[:,side]-logits[:,1-side],np.log(base[first]),np.log(base[second])])
features_pair=[features(0),features(1)]
train_edge=left<n;test_edge=np.flatnonzero(~train_edge);post_tables=np.zeros((len(edges),3,3));testparts=[]
folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=143).split(tr,y,tr.text))
for fit,held in folds:
    ti=np.flatnonzero(np.isin(left,fit));vi=np.flatnonzero(np.isin(left,held));evaluate=np.r_[vi,test_edge]
    x=np.concatenate([v[ti] for v in features_pair]);target=np.r_[3*y[left[ti]]+y[right[ti]],3*y[right[ti]]+y[left[ti]]]
    clf=HistGradientBoostingClassifier(max_iter=95,max_leaf_nodes=9,min_samples_leaf=48,l2_regularization=9,random_state=42)
    clf.fit(x,target)
    both=[]
    for side in (0,1):
        z=np.zeros((len(evaluate),9));z[:,clf.classes_]=clf.predict_proba(features_pair[side][evaluate]);z=z.reshape(-1,3,3)
        both.append(z if side==0 else z.transpose(0,2,1))
    z=np.mean(both,axis=0);post_tables[vi]=z[:len(vi)];testparts.append(z[len(vi):])
post_tables[test_edge]=np.mean(testparts,0)
adj={}
for k,(i,j) in enumerate(edges):adj.setdefault(i,[]).append((j,k))
weights=[(0.,0.)]+[(x,z) for x in (.15,.35,.60,.90) for z in (0.,.3,.65)]
output=np.zeros((len(weights),len(df),3))
for _,g in df.groupby('text',sort=False):
    ix=g.index.to_numpy();coords={i:k for k,i in enumerate(ix)}
    states=np.array(list(product(range(3),repeat=len(ix))))
    unary=np.log(base[ix])[np.arange(len(ix)),states].sum(1);relation=np.zeros_like(unary);direction=np.zeros_like(unary)
    for i in ix:
        for j,k in adj.get(i,[]):
            li,lj=states[:,coords[i]],states[:,coords[j]]
            learned=post_tables[k].clip(1e-6);old=(base[i,:,None]*base[j,None,:]).clip(1e-6)
            # Marginalize orientation within each unordered pair of classes before applying the first correction.
            learned_pair=learned+learned.T;old_pair=old+old.T
            sym=np.log(learned_pair/old_pair).clip(-4,4)
            sign=(np.log(learned/old)-sym).clip(-4,4)
            relation+=sym[li,lj];direction+=sign[li,lj]
    for k,(r,s) in enumerate(weights):
        p=softmax(unary+r*relation+s*direction)
        output[k,ix]=np.stack([p@(states==lab) for lab in range(3)],axis=1)
oof=np.zeros_like(base[:n]);tests=[];selected=[]
for fit,held in folds:
    k=max(range(len(weights)),key=lambda k:f1_score(y[fit],output[k,fit].argmax(1),average='macro'))
    oof[held]=output[k,held];tests.append(output[k,n:]);selected.append(weights[k])
pred=np.mean(tests,axis=0)
print('cross-claim NLI factor OOF',100*f1_score(y,oof.argmax(1),average='macro'),'weights',selected)
np.savez(root/f'{a.output}-probs.npz',train=oof,test=pred)
te[['id']].assign(label=labels[pred.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/f'{a.output}.csv',index=False)

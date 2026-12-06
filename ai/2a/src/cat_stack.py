"""Learn edit patterns, source evidence and interactions among factuality estimators with CatBoost."""
import argparse
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import re
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier,Pool
from scipy.special import softmax
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from relation import words,overlap,originals
from transfer_edits import spans

root=Path(__file__).resolve().parent
arg=argparse.ArgumentParser()
arg.add_argument('--base',default='set-crf')
arg.add_argument('--encoders',nargs='+',default=['align','bert-cf','set'])
arg.add_argument('--output',default='cat-stack')
arg.add_argument('--frozen',default='nli.npy')
arg.add_argument('--additional',nargs='*',default=[])
args=arg.parse_args()
tr,te,sample=[pd.read_csv(root/'data'/f'{p}.csv') for p in ('train','test','sample_submission')]
df=pd.concat([tr,te],ignore_index=True);n=len(tr)
classes=np.array(['contradicted','not_stated','supported']);y=pd.Categorical(tr.label,categories=classes).codes.astype(int)
def probs(name):
    z=np.load(root/f'{name}-probs.npz')
    return np.vstack([z['train'],z['test']])
base=probs(args.base)
info=np.load(root/'relation-scores.npz')
nodes=np.column_stack([np.log(base.clip(1e-7)),*[np.log(probs(k).clip(1e-7)) for k in args.encoders],
                      *np.concatenate([info['oof'],info['test']],axis=1),np.load(root/args.frozen)])
allnum=[nodes]
for name in args.additional:allnum.append(np.load(root/name))
D=nodes.shape[1]
def typ(w):
    if w.startswith('⟦'):return 'entity'
    if any(v.isdigit() for v in w):return 'number'
    return 'word'
def shape(terms):
    return '|'.join(typ(w) for w in terms[:4]) or '-'
def lex(terms):
    return ' '.join('NUM' if w.isdigit() else w[:6] for w in terms[:5]) or '-'
def near_features(own,other,source,shared,doc):
    src=set(source);stem={w[:5] for w in source}
    def score(a):
        support=[w[:5] in stem for w in a]
        return [*overlap(a,source),*originals(a,source),len(set(a)&src),sum(support),np.mean(support) if support else 0]
    x=np.array(score(own));z=np.array(score(other))
    ngram=lambda v:' '.join(v) in doc.lower() if v else False
    return [*x,*z,*(x-z),*overlap(shared,source),ngram(own),ngram(other)]
nums={};cats={}
for doc,g in df.groupby('text',sort=False):
    ids=g.index.to_numpy();p=words(doc);tokens={i:words(c) for i,c in g.claim.items()}
    for i in ids:
        sim=[]
        for j in ids:
            if j!=i:sim.append((SequenceMatcher(None,tokens[i],tokens[j],autojunk=False).ratio(),j))
        sim.sort(reverse=True)
        a=tokens[i];b=tokens[sim[0][1]] if sim else []
        matcher=SequenceMatcher(None,a,b,autojunk=False)
        own=[];other=[];shared=[];patterns=[];prev=[];after=[]
        for op,l,h,k,z in matcher.get_opcodes():
            if op=='equal':shared+=a[l:h]
            else:
                patterns.append(op);own+=a[l:h];other+=b[k:z]
                prev+=a[max(0,l-1):l];after+=a[h:h+1]
        numeric=[len(ids),len(p),len(a),len(b),len(own),len(other),len(patterns),matcher.ratio(),
                 *near_features(own,other,p,shared,doc),*overlap(a,p),*originals(a,p)]
        for k in range(2):
            if len(sim)>k:
                dist,j=sim[k];numeric.extend([dist,*nodes[j],*(nodes[i]-nodes[j])])
            else:numeric.extend([0.]*(1+2*D))
        row=nodes[ids]
        numeric.extend((nodes[i]-row.mean(0)).tolist());numeric.extend((row.max(0)-row.min(0)).tolist())
        nums[i]=numeric
        sr={w[:5] for w in p}
        lo,ro=lex(own),lex(other)
        present=('/'.join([''.join('1' if w[:5] in sr else '0' for w in terms[:5]) for terms in (own,other)]))
        cats[i]=[lo,ro,lo+'>'+ro,shape(own),shape(other),shape(own)+'>'+shape(other),lex(prev),lex(after),lex(prev)+'|'+lo+'|'+lex(after),
                 present,'+'.join(patterns[:3]) or '-',str(len(ids))+'_'+shape(own),lo+'|'+present,ro+'|'+present]
x=np.column_stack([*allnum,np.array([nums[i] for i in df.index])]).astype('float32')
x=pd.DataFrame(x,columns=[f'n{k}' for k in range(x.shape[1])])
cat=pd.DataFrame([cats[i] for i in df.index]);cat.columns=[f'c{k}' for k in range(cat.shape[1])]
x=pd.concat([x,cat],axis=1);categorical=cat.columns.tolist()
folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(tr,y,tr.text))
oof=np.zeros((n,3));tests=[]
for fold,(fit,held) in enumerate(folds):
    model=CatBoostClassifier(iterations=630,depth=5,learning_rate=.042,l2_leaf_reg=7,random_seed=1242+fold,
        loss_function='MultiClass',allow_writing_files=False,thread_count=3,verbose=False,random_strength=.6,one_hot_max_size=5,max_ctr_complexity=1)
    model.fit(Pool(x.iloc[fit],y[fit],cat_features=categorical))
    oof[held]=model.predict_proba(Pool(x.iloc[held],cat_features=categorical))
    tests.append(model.predict_proba(Pool(x.iloc[n:],cat_features=categorical)))
    print('cat fold',fold,'F1',f1_score(y[held],oof[held].argmax(1),average='macro'),flush=True)
def blend(a,b,w):return softmax((1-w)*np.log(a.clip(1e-8))+w*np.log(b.clip(1e-8)),axis=1)
pred=np.zeros_like(oof);weights=[]
for fit,held in folds:
    w=max([0,.25,.5,.75,1.],key=lambda v:f1_score(y[fit],blend(base[fit],oof[fit],v).argmax(1),average='macro'))
    pred[held]=blend(base[held],oof[held],w);weights.append(w)
test=blend(base[n:],np.mean(tests,0),np.mean(weights))
print('cat alone',100*f1_score(y,oof.argmax(1),average='macro'),'blend',100*f1_score(y,pred.argmax(1),average='macro'),'weights',weights)
np.savez(root/f'{args.output}-probs.npz',train=pred,test=test)
te[['id']].assign(label=classes[test.argmax(1)]).set_index('id').loc[sample.id].reset_index().to_csv(root/f'{args.output}.csv',index=False)

"""Recognize recurring author footers, headlines and linked entities independently of calendar time."""
from collections import Counter
import re
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score
from ad9 import URL,old,D,numeric,rank
from style_run import splits
from stress import stress_splits,thin

def keys(s):
    raw=str(s).lower().replace('ё','е')
    links=list(URL.finditer(raw))
    s=URL.sub(lambda m:' DOMAIN '+m.group(1).replace('.','_')+' ',raw)
    s=re.sub(r'\d+',' N ',s)
    words=re.findall(r'[а-яa-z_]+',s.lower()) or ['empty']
    words=[t[:8] for t in words]
    seq=[]
    for region in [words,words[::-1]]:
        for size in [1,2,3,5,8,12]:
            seq.append('|'.join(region[:size]))
    norm=' '.join(s.split())
    for sc in [norm,norm[::-1]]:
        for length in [9,20,42]:seq.append(sc[:length])
    call=re.findall(r'@([a-z0-9_]{3,})|t\.me/([a-z0-9_]{3,})',raw)
    accounts=[a or b for a,b in call]
    hosts=[l.group(1).strip('.').removeprefix('www.') for l in links]
    tags=re.findall(r'#([\wа-я]+)',raw)
    # Missing entities are represented explicitly; their usual presence differs by channel.
    for items in [accounts,hosts,tags]:
        seq.extend([items[0] if items else None,items[-1] if items else None])
    cta=re.findall(r'(?:подпиш|подписыва|переходи|переходите|смотрит|читайте|закаж|купи|заброниру)\S*\s+(\w+)\s+(\w+)',s.lower())
    seq.append('|'.join(cta[-1]) if cta else None)
    return seq

def stat(frame,values):
    channels=frame.channel.to_numpy();y=frame.is_ad.to_numpy()
    maps=[];size=Counter(channels);prior=frame.is_ad.mean()
    for col in values.T:
        pool=[Counter(),Counter()]
        local=[Counter(),Counter()]
        concentration=[Counter(),Counter()]
        for c,t,l in zip(channels,col,y):
            if t is None:continue
            pool[l][t]+=1;local[l][c,t]+=1
        for l in (0,1):
            for (c,_),n in local[l].items():concentration[l][c]=max(n,concentration[l][c])
        maps.append((pool,local,concentration))
    return dict(maps=maps,size=dict(size),prior=prior)
def transform(ref,values,channel):
    rows=[]
    for c,doc in zip(channel,values):
        f=[];cs=ref['size'].get(c,0)
        for t,(glob,loc,signature) in zip(doc,ref['maps']):
            p=glob[1][t];n=glob[0][t];lc=loc[1][c,t];ln=loc[0][c,t]
            prior=(p+4*ref['prior'])/(n+p+4)
            post=(lc+4*prior)/(ln+lc+4)
            f.extend([np.log1p(n+p),prior,np.log1p(ln+lc),post,
                      ln/(1+signature[0][c]),signature[0][c]/(3+cs),lc/(1+signature[1][c])])
        rows.append(f)
    return np.asarray(rows,dtype=np.float32)
def build(vals,z,a):
    y=a.is_ad.to_numpy();x=[];labels=[]
    for tr,va in StratifiedGroupKFold(3,shuffle=True,random_state=2939).split(a,y,old.norm(a)):
        ref=stat(a.iloc[tr],vals[tr]);f=transform(ref,vals[va],a.channel.iloc[va])
        x.append(np.column_stack([f,z[va]]));labels.extend(y[va])
    tree=HistGradientBoostingClassifier(max_iter=145,max_leaf_nodes=12,l2_regularization=7,min_samples_leaf=25,
                                        random_state=2939).fit(np.vstack(x),labels)
    return stat(a,vals),tree
def predict(model,vals,z,frame):
    ref,tree=model
    return rank(tree.decision_function(np.column_stack([transform(ref,vals,frame.channel),z])))
def main():
    a=pd.read_csv(old.ROOT/'data/9/train.csv');vals=np.asarray([keys(s) for s in a.text.fillna('')],dtype=object)
    z=numeric(a);folds=splits(a)
    for k,f in stress_splits(a).items():folds[k]=[f]
    for k,fs in folds.items():
        for i,(tr,va) in enumerate(fs):
            dest=D/f'sig_{k}_{i}.npz'
            if dest.exists():continue
            t=a.iloc[tr] if k!='thinned' else thin(a.iloc[tr]);q=a.iloc[va]
            model=build(vals[tr],z[tr],t);p=predict(model,vals[va],z[va],q)
            np.savez_compressed(dest,id=q.id,pred=p)
            print(k,i,roc_auc_score(q.is_ad,p),flush=True);del model
if __name__=='__main__':main()

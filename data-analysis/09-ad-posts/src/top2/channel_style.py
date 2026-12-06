"""Estimate how closely a post resembles the usual writing in its own and comparable channels."""
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from sklearn.ensemble import HistGradientBoostingClassifier
from ad9 import URL,tokens,old,rank,numeric
import re
def signatures(text):
    s=str(text)
    urls=list(URL.finditer(s));s=URL.sub(' ССЫЛКА ',s)
    s=re.sub(r'@\w+',' УПОМИНАНИЕ ',s)
    words=re.findall(r'[А-ЯЁа-яёA-Za-z]+|\d+|[^\w\s]',s)
    result=[]
    for t in words:
        if t.isalpha():
            if len(t)<4:result.append(t.lower())
            elif t.isupper():result.append('UPPER')
            elif t[0].isupper():result.append('Title')
            else:result.append('word')
        else: result.append('NUM' if t.isdigit() else t)
    out=['S'+a+' '+b+' '+c for a,b,c in zip(result,result[1:],result[2:])]
    # Mark prefix/suffix separately; many channels consistently sign editorial posts.
    out+=['T'+t for t in result[-15:]]+['H'+t for t in result[:10]]
    out+=['domain'+q.group(1).lower() for q in urls]
    return out or ['EMPTY']
def intro(s):return ' '.join(t[:7] for t in tokens(s)[:42])
def end(s):return ' '.join(t[:7] for t in tokens(s)[-45:])
def body(s):return ' '.join(t[:7] for t in tokens(s)[:550])
def matrices(df):
    result=[]
    for f in [intro,end,body,signatures]:
        if f==signatures:
            hv=HashingVectorizer(n_features=2**16,alternate_sign=False,norm=None,dtype=np.float32,analyzer=f)
            x=hv.transform(df.text.fillna(''))
        else:
            hv=HashingVectorizer(n_features=2**17,alternate_sign=False,norm=None,dtype=np.float32,ngram_range=(1,2),token_pattern=r'(?u)\b\w+\b')
            x=hv.transform(df.text.fillna('').map(f))
        x.data=1+np.log(x.data)
        result.append(x.tocsr())
    return result
def index(mats,frame):
    layers=[]
    for mat in mats:
        df=np.asarray(mat.sign().sum(0)).ravel()
        idf=(1+np.log((1+len(frame))/(1+df))).astype(np.float32)
        layers.append((idf,normalize(mat.multiply(idf)).tocsr()))
    return dict(layers=layers,channel=frame.channel.to_numpy(),category=frame.channel_category.to_numpy(),label=frame.is_ad.to_numpy())
def similarity_features(model,mats,q,unknown=False):
    channels=model['channel'];categories=model['category'];y=model['label']
    indices=np.arange(len(y))
    maskbychannel={s:indices[channels==s] for s in np.unique(channels)}
    maskbycat={s:indices[categories==s] for s in np.unique(categories)}
    empty=np.zeros(0,dtype=int);output=[]
    for (idf,ref),query in zip(model['layers'],mats):
        transformed=normalize(query.multiply(idf)).tocsr()
        batches=[]
        for start in range(0,len(q),48):
            sim=(transformed[start:start+48]@ref.T).toarray()
            for row,channel,category in zip(sim,q.channel.iloc[start:start+48],q.channel_category.iloc[start:start+48]):
                groups=[indices,maskbycat.get(category,empty),empty if unknown else maskbychannel.get(channel,empty)]
                vals=[]
                for ids in groups:
                    # Three scopes: all posts, same category, same channel.
                    scores=row[ids];labs=y[ids]
                    if len(ids):
                        k=min(len(ids),9)
                        top=np.argpartition(scores,-k)[-k:]
                        w=np.exp(10*(scores[top]-scores[top].max()))
                        vals.extend([(w*labs[top]).sum()/w.sum(),np.log1p(len(ids)),(labs.sum()+1)/(len(ids)+2)])
                    else: vals.extend([.22,0,.22])
                    for label in [0,1]:
                        valsc=scores[labs==label]
                        if len(valsc):
                            k=min(4,len(valsc));near=np.partition(valsc,-k)[-k:]
                            vals.extend([valsc.mean(),valsc.max(),near.mean(),np.mean(valsc>.28)])
                        else: vals.extend([0]*4)
                batches.append(vals)
        output.append(np.asarray(batches,dtype=np.float32))
    return np.column_stack(output)
def build(train,raw,z):
    y=train.is_ad.to_numpy()
    groups=old.norm(train)
    oof=[];labels=[];weights=[]
    for tr,va in StratifiedGroupKFold(3,shuffle=True,random_state=912).split(train,y,groups):
        ref=index([m[tr] for m in raw],train.iloc[tr])
        val=train.iloc[va];inp=[m[va] for m in raw]
        f=similarity_features(ref,inp,val)
        oof.append(np.column_stack([f,z[va]]));labels.extend(y[va]);weights.extend(np.ones(len(va)))
        # A channel can be unseen at inference. For some training examples suppress
        # only within-channel similarity while preserving category/global neighbours.
        aug=f[::3].copy()
        for k in range(4):aug[:,k*33+22:k*33+33]=[.22,0,.22]+[0]*8
        oof.append(np.column_stack([aug,z[va][::3]]));labels.extend(y[va][::3]);weights.extend(np.full(len(aug),.75))
    learner=HistGradientBoostingClassifier(max_iter=155,max_leaf_nodes=12,min_samples_leaf=24,l2_regularization=9,
                                            random_state=912).fit(np.vstack(oof),labels,sample_weight=weights)
    return dict(index=index(raw,train),learner=learner)
def predict_style(model,raw,z,q):
    f=np.column_stack([similarity_features(model['index'],raw,q),z])
    return rank(model['learner'].decision_function(f))

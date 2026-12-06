"""Rank individual explanations, keeping the two operand mentions distinct."""
from datetime import date
import json
from pathlib import Path
import re
import sys
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupKFold
from quantities import candidates,read,temporal_unit
from compare import compare

root=Path(__file__).resolve().parent
data=root/'data'
sys.path.insert(0,str(data))
import score
train,test=[read(data/f'{s}.csv') for s in ('train','test')]
q=pd.concat([train,test])
gold=score.load_gold([str(data/'train.csv')])
groups=read(data/'train_groups.csv').loc[train.index,'group'].values
cor=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
docrow={int(j):i for i,j in enumerate(cor.index)}
chunks=np.load(root/'passage-offsets.npy',mmap_mode='r')
emb=np.load(root/'passage-embeddings.npy',mmap_mode='r')
full=np.load(root.parent/'e5-vectors.npy',mmap_mode='r')
ranked=json.loads((root/'grounded-ranks.json').read_text())
def load(name):return pd.concat([read(name.parent/(name.name+s+'.csv')) for s in ('-oof','')]).loc[q.index]
base=load(root/'grounded')
other=load(root/'timeline')
def words(s):return {w[:5] for w in re.findall(r'\w{3,}',s.lower().replace('ё','е'))}
def scalar(s):
    try:return float(s)
    except ValueError:return 0.
def build(i,ids,fit_only):
    r=q.iloc[i]
    posts=[(cor.at[j,'text'],pd.Timestamp(cor.at[j,'date']).date()) for j in ids]
    assert all(str(t)<=r.asked_at for _,t in posts)
    keys,raw=candidates(r,posts)
    order=np.argsort(-raw[:,0],kind='stable')
    use=set(keys[k] for k in order[:65])|{a for a,_ in ranked.get(r.name,[])}
    target=score.norm(r.answer,r.answer_format)[0] if i<len(train) else None
    if fit_only:
        use.update(a for a in keys if score.correct(score.norm(a,r.answer_format)[0],target,r.answer_format))
    trace=candidates(r,posts,use)
    text=r.question.lower()
    halves=re.split(r'\b(?:между|и|до|после|чем|по сравнению с|когда|от момента|с момента)\b',text)
    terms=words(text);left=words(' '.join(halves[:max(1,len(halves)//2)]));right=words(' '.join(halves[max(1,len(halves)//2):]))
    unit=words(r.unit)
    names=words(' '.join(re.findall(r'\b[А-ЯЁ][а-яё]{2,}',r.question)))
    flags=[float(t in text) for t in ('на сколько','во сколько','между','всего','разниц','прош','полных','измен','впервые','последн','сумм')]
    flag_unit=temporal_unit(r.unit)
    asked=date.fromisoformat(r.asked_at)
    cache={}
    def mention(rank,pos):
        if (rank,pos) in cache:return cache[rank,pos]
        t,pub=posts[rank] if rank<len(posts) else (text,asked)
        before=t[max(0,pos-85):pos]
        after=t[pos:pos+115]
        wc=words(before+after)
        row=docrow[ids[rank]] if rank<len(ids) else -1
        similarity=float(full[len(q)+row]@full[i]) if row>=0 else 0
        passage_score=similarity
        if row>=0:
            s=np.searchsorted(chunks[:,0],row)
            e=np.searchsorted(chunks[:,0],row,side='right')
            if e>s:
                ix=s+np.flatnonzero((chunks[s:e,1]<=pos)&(chunks[s:e,2]>=pos))
                if len(ix):passage_score=float(np.max(emb[len(q)+ix].astype('f')@emb[i].astype('f')))
        f=[rank,(asked-pub).days,pos/max(1,len(t)),similarity,passage_score,len(terms&wc),len(unit&words(after[:42])),
           len(unit&words(before[-30:])),len(names&wc),len(left&wc),len(right&wc),len(terms&words(t[:145])),
           *[t in (before+after).lower() for t in ('план','будет','состав','тыс','млн','год','прош','увелич','сниз')]]
        cache[rank,pos]=(f,wc,pub)
        return f,wc,pub
    xx=[];ans=[];align=[];matches=[]
    gold_docs=set(gold[i]['_G']) if i<len(train) else set()
    for k,a in enumerate(keys):
        if a not in use:continue
        for op,j,p,l,h,pos,rr in trace.get(a,[]):
            f,w,dt=mention(j,p);g,z,dd=mention(h,pos)
            x=[*flags,flag_unit,*raw[k,:20],op,*f,*g,len((w|z)&terms),len((w&z)&terms),
               len((w|z)&names),len(w&z),j==h,abs((dt-dd).days),(dt-dd).days,j<h,p<pos,
               np.log1p(abs(scalar(l))),np.log1p(abs(scalar(rr))),scalar(l)>scalar(rr)]
            xx.append(x);ans.append(a)
            refs={ids[n] for n in (j,h) if n<len(ids)}
            align.append(len(refs&gold_docs)/max(1,len(refs)))
            matches.append(score.correct(score.norm(a,r.answer_format)[0],target,r.answer_format) if i<len(train) else False)
    return np.array(xx,dtype='f'),np.array(ans),np.array(align),np.array(matches)

original={};augmented={}
for i,r in enumerate(q.itertuples()):
    if r.answer_format not in ('number','date'):continue
    ix=list(dict.fromkeys(map(int,(base.evidence.iat[i]+' '+other.evidence.iat[i]).split())))[:8]
    original[i]=build(i,ix,False)
    if i<len(train):
        positives=[int(j) for j in train.evidence.iat[i].split() if str(cor.at[int(j),'date'])<=r.asked_at]
        if positives:
            alt=list(dict.fromkeys(positives[:4]+ix))[:8]
            np.random.default_rng(42+i).shuffle(alt)
            augmented[i]=build(i,alt,True)
    if i%100==0:print('prepared',i,flush=True)
folds=list(GroupKFold(4).split(train,groups=groups))
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
pred=base.copy()
tables={}
for fold,(fit,held) in enumerate(folds):
    xx=[];yy=[];ww=[]
    for i in fit:
        for src,scale in [(original,1),(augmented,.65)]:
            if i not in src:continue
            x,values,aligned,positive=src[i]
            if not positive.any() or positive.all():continue
            confidence=np.where(positive,.25+.75*aligned,1.)
            w=np.where(positive,.45/max(1,positive.sum()),.55/max(1,(~positive).sum()))
            xx.append(x);yy.append(positive);ww.append(confidence*w*scale*np.sqrt(gold[i]['_w']))
    X=np.vstack(xx);Y=np.concatenate(yy);W=np.concatenate(ww)
    m=CatBoostClassifier(iterations=350,depth=6,learning_rate=.045,l2_leaf_reg=6,random_seed=42,
                         thread_count=2,verbose=False,allow_writing_files=False)
    m.fit(X,Y,sample_weight=W/W.mean())
    for i in held:
        if i not in original:continue
        x,vals,_,_=original[i]
        if not len(x):continue
        logits=m.predict(x,prediction_type='RawFormulaVal')
        top={}
        for a,v in zip(vals,logits):top[a]=max(top.get(a,-100),v)
        pick=sorted(top,key=top.get,reverse=True)[:12]
        tables[q.index[i]]=[(a,float(top[a])) for a in pick]
        pred.at[q.index[i],'answer']=pick[0]
    print('fold',fold,flush=True)
for part,s in [(train,'-oof'),(test,'')]:pred.loc[part.index].to_csv(root/f'expression{s}.csv')
(root/'expression-ranks.json').write_text(json.dumps(tables))
compare(root/'grounded-oof.csv',root/'expression-oof.csv')

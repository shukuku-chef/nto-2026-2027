"""Nested story validation. Every supervised step is refitted inside the outer split."""
from pathlib import Path
import json
import re
import sys
import numpy as np
import pandas as pd
from catboost import CatBoostRanker,Pool
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from matched_retrieval import Archive
from quantities import candidates
from compare import compare

here=Path(__file__).resolve().parent
data=here/'data'
sys.path.insert(0,str(data))
import score
test_only = "--test-only" in sys.argv
archive=Archive(inductive=test_only or "--inductive" in sys.argv)
q,train,test=archive.q,archive.train,archive.test
cor=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
gold=archive.gold
groups=archive.groups
out=pd.DataFrame('',index=q.index,columns=['answer','evidence'])
hints={}
def posts(i,ids):
    r=q.iloc[i]
    p=[(cor.at[int(j),'text'],pd.Timestamp(cor.at[int(j),'date']).date()) for j in ids]
    assert all(str(t)<=r.asked_at for _,t in p)
    return p
def pool(i,ev,view):
    sl=slice(archive.offset[i],archive.offset[i+1])
    raw=archive.ids[sl][np.argsort(-archive.x[sl,9],kind='stable')[:5]]
    ids=list(dict.fromkeys(ev.split()+list(map(str,raw))))[:8]
    r=q.iloc[i]
    if view and i<len(train):
        positives=[str(j) for j in gold[i]['_G'] if str(cor.at[j,'date'])<=r.asked_at]
        if not positives:return None
        ids=list(dict.fromkeys(positives[:4]+ids))[:8]
        np.random.default_rng(42+i).shuffle(ids)
    return candidates(r,posts(i,ids))
def terms(s):
    return {w[:5] for w in re.findall(r'\w{3,}',s.lower())}
def option_features(i,ev):
    r=q.iloc[i]
    opts=json.loads(r.options)
    p=posts(i,ev.split())
    x=[]
    for o in opts:
        t=terms(o[2:])
        h=[]
        for text,d in p:
            words=terms(text)
            h.append([len(t&words)/max(1,len(t)),len(t&terms(text[:150])),len(words&terms(r.question)),
                      max((len(t&terms(s)) for s in re.split(r'[.!?\n]',text)),default=0)])
        h=np.array(h) if h else np.zeros((1,4))
        x.append([*h[0],*h.max(0),*h.mean(0),len(t)])
    return np.array(x)
def question_context(i,ev):
    r=q.iloc[i]
    texts=[]
    for t,_ in posts(i,ev.split()[:3]):
        sentences=re.split(r'(?<=[.!?])\s+|\n+',t)
        qry=terms(r.question)
        texts.append(max(sentences,key=lambda s:len(qry&terms(s)))[:190])
    return r.question+' '+r.question+' '+' '.join(texts)

folds=list(GroupKFold(4).split(train,groups=groups))
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
for k,(fit,held) in enumerate(folds):
    if test_only and k != 4:
        continue
    folder=here/('strict-inductive-folds' if archive.inductive else 'strict-folds')
    folder.mkdir(exist_ok=True)
    checkpoint=folder/f'{k}.json'
    if checkpoint.exists():
        chunk=json.loads(checkpoint.read_text())
        for qid,rec in chunk.items():
            out.loc[qid]=[rec['answer'],rec['evidence']]
            if 'hints' in rec:hints[qid]=rec['hints']
        continue
    ranks={}
    for inner_fit,inner_val in GroupKFold(3).split(fit,groups=groups[fit]):
        ranks.update(archive.retrieve(fit[inner_fit],fit[inner_val]))
    ranks.update(archive.retrieve(fit,held))
    for i in held:out.at[q.index[i],'evidence']=ranks[i]
    xx,yy,gr,weights=[],[],[],[]
    for i in fit:
        r=q.iloc[i]
        if r.answer_format not in ('number','date'):continue
        for v in (0,1):
            item=pool(i,ranks[i],v)
            if item is None:continue
            keys,x=item
            target=score.norm(r.answer,r.answer_format)[0]
            y=[int(score.correct(score.norm(a,r.answer_format)[0],target,r.answer_format)) for a in keys]
            if not any(y) or all(y):continue
            xx.append(x);yy.extend(y);gr.extend([2*i+v]*len(y))
            weights.extend([(1 if v==0 else .5)*np.sqrt(gold[i]['_w'])]*len(y))
    model=CatBoostRanker(loss_function='PairLogit:max_pairs=150',iterations=330,depth=5,
                         learning_rate=.055,l2_leaf_reg=6,random_seed=42,thread_count=2,
                         verbose=False,allow_writing_files=False)
    model.fit(Pool(np.vstack(xx),label=yy,group_id=gr,group_weight=weights))
    for i in held:
        r=q.iloc[i]
        if r.answer_format in ('number','date'):
            keys,x=pool(i,ranks[i],0)
            order=np.argsort(-model.predict(x),kind='stable')[:6]
            hints[q.index[i]]=[keys[j] for j in order]
            out.at[q.index[i],'answer']=keys[order[0]]
    for fmt in ('yesno','status','choice'):
        f=[i for i in fit if q.answer_format.iat[i]==fmt]
        v=[i for i in held if q.answer_format.iat[i]==fmt]
        if not v:continue
        if fmt=='choice':
            xx=[option_features(i,ranks[i]) for i in f]
            y=[label==q.answer.iat[i] for i,x in zip(f,xx) for label in 'abcd'[:len(x)]]
            m=HistGradientBoostingClassifier(max_iter=70,max_leaf_nodes=5,min_samples_leaf=20,
                                              l2_regularization=7,random_state=42).fit(np.vstack(xx),y)
            for i in v:
                prob=m.predict_proba(option_features(i,ranks[i]))[:,1]
                out.at[q.index[i],'answer']='abcd'[prob.argmax()]
        else:
            vector=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,sublinear_tf=True)
            x=vector.fit_transform([question_context(i,ranks[i]) for i in f])
            clf=LogisticRegression(C=4,max_iter=400).fit(x,q.answer.iloc[f])
            out.loc[q.index[v],'answer']=clf.predict(vector.transform([question_context(i,ranks[i]) for i in v]))
    chunk={q.index[i]:out.loc[q.index[i]].to_dict() for i in held}
    for key in chunk:
        if key in hints:chunk[key]['hints']=hints[key]
    checkpoint.write_text(json.dumps(chunk))
    print('strict fold',k,flush=True)
(here/'strict-hints.json').write_text(json.dumps(hints))
for subset,s in [(train,'-oof'),(test,'')]:
    if test_only and s:
        continue
    out.loc[subset.index].to_csv(here/('strict-symbolic'+s+'.csv'))
if not test_only and (here/'previous-235-oof.csv').exists():
    compare(here/'previous-235-oof.csv',here/'strict-symbolic-oof.csv')

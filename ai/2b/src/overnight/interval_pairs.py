"""Retrieve the two events in a duration question and score ordered pairs of posts."""
from pathlib import Path
from datetime import date
import json
import re
import sys
import numpy as np
import pandas as pd
from catboost import CatBoostRanker,Pool
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupKFold
from compare import read

root=Path(__file__).resolve().parent
base=root.parent
data=root/'data'
sys.path.insert(0,str(data))
import score
train,test=[read(data/f'{s}.csv') for s in ('train','test')]
q=pd.concat([train,test])
gold=score.load_gold([str(data/'train.csv')])
groups=read(data/'train_groups.csv').loc[train.index,'group']
def table(p):
    return pd.concat([read(p.parent/(p.name+s+'.csv')) for s in ('-oof','')]).loc[q.index]
original=table(root/'three-reads-final')
sources=[table(root/'kaggle/portable-output'/n) for n in ('restricted4','restricted4-v1','restricted4-v2')]
retr=[original,*sources,table(root/'grounded-support'),table(root/'timeline'),table(root/'clauses')]
cor=pd.read_parquet(data/'corpus.parquet')
dates=pd.to_datetime(cor.date)
day=dates.to_numpy(dtype='datetime64[D]').astype('int32')
month=(dates.dt.year*12+dates.dt.month).to_numpy()
dom=dates.dt.day.to_numpy()
pids=cor.post_id.to_numpy()
positions=pd.Index(pids)
emb=np.load(base/'e5-vectors.npy',mmap_mode='r')
docs=emb[len(q):]
prior=np.load(base/'retrieval-candidates.npz')['idx']
active=[i for i,r in enumerate(q.itertuples()) if r.answer_format=='number' and r.unit.strip().lower() in {'дней','месяцев','полных месяцев','лет','год'}]
def split_events(question):
    text=re.split(r'(?:ответ\s*[-–—:]|ответьте|округлите)',question.lower())[0]
    start=re.split(r'\b(?:между|с момента|со дня|от момента|с начала|от|после)\b',text,maxsplit=1)
    body=start[-1]
    split=re.split(r'\s+до\s+|,?\s+и\s+(?=(?:новост|извест|сообщ|объяв|момент|дн[еёя]|тем,?\s+что))',body,maxsplit=1)
    if len(split)==1:split=re.split(r',?\s+и\s+',body,maxsplit=1)
    if len(split)==1:split=[text,body]
    return [s.strip(' .?!,—') or text for s in split]
events=[s for i in active for s in split_events(q.question.iat[i])]
def terms(text):
    return [w[:6] for w in re.findall(r'[а-яa-z0-9]{2,}',text.lower().replace('ё','е'))]
vectorizer=TfidfVectorizer(analyzer=terms,min_df=2,max_df=.82,dtype=np.float32,sublinear_tf=True)
mat=vectorizer.fit_transform(cor.text.fillna(''))
lexq=vectorizer.transform(q.question.iloc[active])
lexevents=vectorizer.transform(events)
import torch
from transformers import AutoModel,AutoTokenizer
torch.set_num_threads(2)
tok=AutoTokenizer.from_pretrained(base/'e5-fp16',local_files_only=True)
encoder=AutoModel.from_pretrained(base/'e5-fp16',local_files_only=True,dtype=torch.float32).eval()
vec=[]
with torch.inference_mode():
    for k in range(0,len(events),24):
        inp=tok(['query: '+s for s in events[k:k+24]],padding=True,truncation=True,max_length=128,return_tensors='pt')
        h=encoder(**inp).last_hidden_state
        v=(h*inp.attention_mask[:,:,None]).sum(1)/inp.attention_mask.sum(1,keepdim=True)
        vec.extend(torch.nn.functional.normalize(v,dim=1).numpy())
del encoder
features={};outcomes={};keys={}
def scale(s):
    return (s-np.quantile(s,.90))/(np.max(s)-np.quantile(s,.90)+1e-8)
for k,i in enumerate(active):
    r=q.iloc[i]
    allowed=np.where(day<=np.datetime64(r.asked_at,'D').astype(int))[0]
    if len(allowed)<2:continue
    tokens=(mat @ lexevents[k*2:k*2+2].T).toarray()
    lexical=(mat @ lexq[k].T).toarray().ravel()
    sem=docs@np.stack([vec[2*k],vec[2*k+1],emb[i]],axis=1)
    strengths=np.column_stack([scale(s[allowed]) for s in (tokens[:,0],tokens[:,1],lexical,sem[:,0],sem[:,1],sem[:,2])])
    full=np.zeros((len(day),6),dtype='float32')
    full[allowed]=strengths
    votes=np.zeros(len(day),dtype=np.float32)
    for t in retr:
        ids=[int(p) for p in t.evidence.iat[i].split()]
        for n,pos in enumerate(positions.get_indexer(ids)):
            if pos>=0:votes[pos]+=1/(n+1)
    fixed=np.array([j for j in prior[i] if j>=0 and day[j]<=np.datetime64(r.asked_at,'D').astype(int)])
    rankings=[]
    for end in (0,1):
        heat=.27*strengths[:,end]+.25*strengths[:,end+3]+.25*strengths[:,2]+.23*strengths[:,5]
        best=allowed[np.argsort(-heat,kind='stable')[:45]]
        rankings.append(np.unique(np.r_[best,fixed[:30],np.flatnonzero(votes)]).astype(int))
    left=np.repeat(rankings[0],len(rankings[1]))
    right=np.tile(rankings[1],len(rankings[0]))
    keep=day[right]>day[left]
    left,right=left[keep],right[keep]
    if not len(left):continue
    gap=day[right]-day[left]
    months=month[right]-month[left]-(dom[right]<dom[left]).astype(int)
    value=gap if r.unit=='дней' else months if 'месяц' in r.unit else months//12
    similarity=np.einsum('ij,ij->i',docs[left],docs[right])
    answer_features=[]
    for src in [original,*sources]:
        try:n=float(src.answer.iat[i])
        except ValueError:n=-1
        answer_features+=[abs(value-n)<=.01*max(abs(n),1),np.log1p(abs(value-n))]
    x=np.column_stack([full[left],full[right],full[left,0]-full[left,1],full[right,1]-full[right,0],similarity,
                       votes[left],votes[right],votes[left]+votes[right],np.minimum(votes[left],votes[right]),
                       np.log1p(gap),months,np.full(len(gap),r.unit=='дней'),*answer_features])
    features[i]=x.astype('float32');keys[i]=(value,left,right)
    if i<len(train):
        try:a=float(r.answer)
        except ValueError:a=-1
        correct=(np.abs(value-a)<=abs(a)*.01)
        g=set(gold[i]['_G'])
        support=np.isin(pids[left],list(g)).astype(int)+np.isin(pids[right],list(g))
        outcomes[i]=np.where(correct,1+support,0)
print('questions',len(features),'candidate pairs',sum(len(v) for v in features.values()),flush=True)
rows=original.copy();proposals={}
for fit,held in [*GroupKFold(4).split(train,groups=groups),(np.arange(len(train)),np.arange(len(train),len(q)))]:
    fitting=[i for i in fit if i in outcomes and np.max(outcomes[i])>=2]
    xx=[];yy=[];owner=[]
    for i in fitting:
        rng=np.random.default_rng(42+int(i))
        y=outcomes[i];pos=np.flatnonzero(y>0);neg=np.flatnonzero(y==0)
        idx=np.r_[pos,rng.choice(neg,min(len(neg),450),replace=False)]
        xx.append(features[i][idx]);yy.extend(y[idx]);owner.extend([i]*len(idx))
    model=CatBoostRanker(loss_function='PairLogit:max_pairs=300',iterations=240,depth=4,learning_rate=.055,l2_leaf_reg=8,random_seed=42,thread_count=2,verbose=False,allow_writing_files=False)
    model.fit(Pool(np.vstack(xx),label=yy,group_id=owner))
    for i in held:
        if i not in features:continue
        vs,left,right=keys[i]
        pred=model.predict(features[i])
        order=np.argsort(-pred,kind='stable')
        alt={}
        for j in order:
            val=str(vs[j])
            if val not in alt:alt[val]=(float(pred[j]),int(pids[left[j]]),int(pids[right[j]]))
            if len(alt)==10:break
        proposals[q.index[i]]=alt
        val=next(iter(alt));_,a,b=alt[val]
        rows.at[q.index[i],'answer']=val
        rows.at[q.index[i],'evidence']=' '.join(list(dict.fromkeys([str(a),str(b),*rows.evidence.iat[i].split()]))[:5])
for subset,s in ((train,'-oof'),(test,'')):rows.loc[subset.index].to_csv(root/('interval-pairs'+s+'.csv'))
(root/'interval-proposals.json').write_text(json.dumps(proposals))

"""Check alternative answers against retrieved passages with a frozen Russian NLI model."""
from pathlib import Path
import json
import re
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

from compare import read, compare

here=Path(__file__).resolve().parent
data=here/'data'
base=here.parent
train,test=[read(data/f'{part}.csv') for part in ('train','test')]
q=pd.concat([train,test])
gold_posts=train.evidence.str.split()
pred=pd.concat([read(base/('arithmetic-dense'+s+'.csv')) for s in ('-oof','')]).loc[q.index]
cor=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
def terms(s):
    return {w[:5] for w in re.findall(r'\w{3,}',s.lower())}
def focus(text,claim):
    sentences=re.split(r'(?<=[.!?])\s+|\n+',text)
    query=terms(claim)
    pick=sorted(range(len(sentences)),key=lambda i:-len(query & terms(sentences[i])))[:3]
    return ' '.join(sentences[i] for i in sorted(pick))[:1000]

def candidates(r):
    if r.answer_format=='choice':
        return [(letter,opt[2:].strip()) for letter,opt in zip('abcd',json.loads(r.options))]
    if r.answer_format=='yesno':
        claim=re.sub(r'^\s*(правда ли,? что|верно ли,? что|известно ли,? что)\s*','',r.question,flags=re.I)
        claim=re.sub(r'\s+ли\b','',claim,flags=re.I).rstrip(' ?')+'.'
        return [('yes',claim),('no',claim)]
    if r.answer_format=='status':
        return [('done','Работы завершены. Событие состоялось.'),
                ('promised','Работы обещают выполнить. Пока это только план.'),
                ('postponed','Срок перенесли, выполнение отложено.'),
                ('cancelled','От планов отказались, событие отменено.')]
    return []

pairs={}
records=[]
def pair(p,h):
    return pairs.setdefault((p,h),len(pairs))
for i,r in enumerate(q.itertuples()):
    options=candidates(r)
    if not options:continue
    retrieved=pred.evidence.iat[i].split()
    variants=[retrieved]
    if i<len(train) and gold_posts.iat[i]:
        correct=[j for j in gold_posts.iat[i] if str(cor.at[int(j),'date'])<=r.asked_at]
        if correct:
            augmented=list(dict.fromkeys(correct[:3]+retrieved))[:5]
            np.random.default_rng(42+i).shuffle(augmented)
            variants.append(augmented)
    for v,ids in enumerate(variants):
        for order,(a,h) in enumerate(options):
            rows=[]
            for rank,doc in enumerate(ids):
                d=cor.loc[int(doc)]
                assert str(d.date)<=r.asked_at
                p=focus(d.text,r.question+' '+h)
                claim=h if r.answer_format=='yesno' else r.question+' Ответ: '+h
                p1=pair(p,h)
                p2=pair(p,claim)
                t=terms(p)
                rows.append([p1,p2,rank,len(terms(h)&t)/max(1,len(terms(h))),
                             len(terms(r.question)&t), (pd.Timestamp(r.asked_at)-pd.Timestamp(d.date)).days,
                             *[w in p.lower() for w in ('будет','состоял','откры','план','заверш','перене','отмен','начал')]])
            records.append((i,v,a,rows))
cache=here/'nli-answer-logits.npy'
if not cache.exists():
    import torch
    from safetensors.torch import load_file
    from transformers import BertConfig,BertForSequenceClassification,BertTokenizer
    w=base.parent/'2a'/'weights'
    state=load_file(str(w/'rubert-int8.safetensors'))
    cfg=BertConfig.from_pretrained(w,local_files_only=True)
    with torch.device('meta'):
        model=BertForSequenceClassification(cfg)
    params={}
    for name,value in state.items():
        if name.endswith('.scale') or name.endswith('position_ids'): continue
        tensor=value.to(device='cuda',dtype=torch.float16)
        if name+'.scale' in state:
            tensor=tensor*state[name+'.scale'].to(device='cuda',dtype=torch.float16)
        params[name]=tensor
    model.load_state_dict(params,strict=True,assign=True)
    # Position and type buffers are non-persistent in recent transformers releases.
    model.bert.embeddings.position_ids=torch.arange(cfg.max_position_embeddings,device='cuda').expand((1,-1))
    model.bert.embeddings.token_type_ids=torch.zeros_like(model.bert.embeddings.position_ids)
    model.eval()
    tok=BertTokenizer.from_pretrained(w,local_files_only=True)
    pairs_list=list(pairs)
    order=sorted(range(len(pairs)),key=lambda k:len(pairs_list[k][0])+len(pairs_list[k][1]))
    result=np.empty((len(order),3),dtype='f')
    with torch.inference_mode():
        for start in range(0,len(order),12):
            idx=order[start:start+12]
            premises,hypotheses=zip(*(pairs_list[j] for j in idx))
            inp=tok(list(premises),list(hypotheses),truncation=True,max_length=224,padding=True,return_tensors='pt').to('cuda')
            result[idx]=model(**inp).logits.float().cpu().numpy()
    np.save(cache,result)
logits=np.load(cache)
assert len(logits)==len(pairs)
xs,owners,views,answers=[],[],[],[]
for i,v,a,rows in records:
    r=q.iloc[i]
    if rows:
        arr=np.array(rows)
        x=np.column_stack([logits[arr[:,0].astype(int)],logits[arr[:,1].astype(int)],arr[:,2:]])
    else: x=np.zeros((1,18))
    xs.append([*x[0],*x.max(0),*x.min(0),*x.mean(0),*(a==s for s in ('yes','no','done','promised','postponed','cancelled')),
               *(r.answer_format==s for s in ('choice','status','yesno')),len(r.question)])
    owners.append(i);views.append(v);answers.append(a)
x=np.array(xs,dtype='f')
owners,views,answers=map(np.array,(owners,views,answers))
groups=read(data/'train_groups.csv').loc[train.index,'group']
folds=list(GroupKFold(4).split(train,groups=groups))
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
values=q.answer.to_numpy()
for fit,held in folds:
    mask=np.isin(owners,fit)
    clf=HistGradientBoostingClassifier(max_iter=95,max_leaf_nodes=8,min_samples_leaf=27,
                                        l2_regularization=7,random_state=42)
    clf.fit(x[mask],values[owners[mask]]==answers[mask],sample_weight=np.where(views[mask]==0,1,.5))
    held_mask=np.isin(owners,held)&(views==0)
    logits=clf.predict_proba(x[held_mask])[:,1]
    sub=owners[held_mask]; opts=answers[held_mask]
    for i in np.unique(sub):
        ix=np.flatnonzero(sub==i)
        pred.iat[i,pred.columns.get_loc('answer')]=opts[ix[logits[ix].argmax()]]
for subset,s in [(train,'-oof'),(test,'')]:
    pred.loc[subset.index].to_csv(here/('nli-answers'+s+'.csv'))
compare(base/'arithmetic-dense-oof.csv',here/'nli-answers-oof.csv')

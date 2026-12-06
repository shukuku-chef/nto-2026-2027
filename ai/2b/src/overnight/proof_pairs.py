"""Describe each possible calculation using just its operands and source passages."""
from datetime import date
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from quantities import candidates,read

here=Path(__file__).resolve().parent
data=here/'data'
sys.path.insert(0,str(data))
import score
train,test=[read(data/f'{part}.csv') for part in ('train','test')]
q=pd.concat([train,test])
base=here.parent
def load(stem):
    return pd.concat([read(stem.parent/(stem.name+s+'.csv')) for s in ('-oof','')]).loc[q.index]
evidence=load(base/'arithmetic-dense').evidence
timeline=load(here/'timeline').evidence
corpus=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
ranked=json.loads((here/'grounded-ranks.json').read_text())
names=['дата сообщения','календарная дата','начало интервала','относительная дата','день недели','день недели',
       'число в посте','в других единицах','расстояние между датами','интервал включительно','календарные месяцы',
       'разность','сумма','отношение','прирост в процентах','доля в процентах','нет данных','обещание']
def describe(r,ids,keys):
    posts=[(corpus.at[int(j),'text'],pd.Timestamp(corpus.at[int(j),'date']).date()) for j in ids]
    assert all(str(d)<=r.asked_at for _,d in posts)
    trace=candidates(r,posts,set(keys))
    def context(j,pos):
        if j==len(posts):return 'Вопрос: '+r.question[:180]
        text,pub=posts[j]
        return str(pub)+' '+' '.join(text[max(pos-100,0):pos+130].split())
    texts=[]
    for a in keys:
        pieces=[]
        for op,j,pos,left,k,end,right in trace.get(a,[]):
            expr=names[op]+': '+left
            if (j,pos)!=(k,end):expr+=' и '+right
            desc=expr+'. '+context(j,pos)
            if (j,pos)!=(k,end):desc+=' / '+context(k,end)
            if desc not in pieces:pieces.append(desc)
            if len(pieces)==2:break
        texts.append('Ответ '+a+' '+r.unit+'. '+' '.join(pieces))
    return texts

rows=[]
for i,r in enumerate(q.itertuples()):
    if r.Index not in ranked:continue
    ix=list(dict.fromkeys((evidence.iat[i]+' '+timeline.iat[i]).split()))[:8]
    keys=[key for key,v in ranked[r.Index]]
    scores=[v for key,v in ranked[r.Index]]
    rows.append(dict(qid=r.Index,view=0,keys=keys,scores=scores,texts=describe(r,ix,keys)))
    if i>=len(train):continue
    annotated=[j for j in r.evidence.split() if str(corpus.at[int(j),'date'])<=r.asked_at]
    if not annotated:continue
    alt=list(dict.fromkeys(annotated[:4]+ix))[:8]
    np.random.default_rng(42+i).shuffle(alt)
    pts=[(corpus.at[int(j),'text'],pd.Timestamp(corpus.at[int(j),'date']).date()) for j in alt]
    possibles,_=candidates(r,pts)
    target=score.norm(r.answer,r.answer_format)[0]
    positives=[a for a in possibles if score.correct(score.norm(a,r.answer_format)[0],target,r.answer_format)]
    if not positives:continue
    eligible=set(possibles)
    negatives=[a for a in keys if a in eligible and a not in positives]
    if len(negatives)<6:
        more=[a for a in possibles if a not in positives and a not in negatives]
        np.random.default_rng(101+i).shuffle(more)
        negatives+=more[:6-len(negatives)]
    keys=positives[:2]+negatives[:8]
    np.random.default_rng(209+i).shuffle(keys)
    rows.append(dict(qid=r.Index,view=1,keys=keys,scores=[0.]*len(keys),texts=describe(r,alt,keys)))
(here/'proof-pairs.json').write_text(json.dumps(rows,ensure_ascii=False))

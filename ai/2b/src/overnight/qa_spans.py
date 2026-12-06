"""Estimate which numbers or dates a Russian extractive reader would point to."""
from pathlib import Path
import argparse
import re
import joblib
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForQuestionAnswering,AutoTokenizer
from compare import read

here=Path(__file__).resolve().parent
data=here/'data'
base=here.parent
parser=argparse.ArgumentParser()
parser.add_argument('model',choices=['tiny','base'])
args=parser.parse_args()
folder=here/'qa-models'/args.model
tok=AutoTokenizer.from_pretrained(folder,local_files_only=True,use_fast=True)
assert tok.is_fast
model=AutoModelForQuestionAnswering.from_pretrained(folder,local_files_only=True,
                dtype=torch.float16,device_map={'':'cuda:0'}).eval()
train,test=[read(data/f'{s}.csv') for s in ('train','test')]
q=pd.concat([train,test])
def get(stem):
    return pd.concat([read(stem.parent/(stem.name+s+'.csv')) for s in ('-oof','')]).loc[q.index]
base_ev=get(base/'arithmetic-dense').evidence
extra=get(here/'timeline').evidence
corpus=pd.read_parquet(data/'corpus.parquet').set_index('post_id')
def questions(r):
    text=r.question.strip(' ?')
    parts=re.split(r'\bмежду\b|\bпо сравнению с\b|, когда\b|\bдо того как\b',text,flags=re.I)
    if len(parts)>1:
        last=re.split(r'\s+и\s+',parts[-1],maxsplit=1)
        parts=(last if len(last)==2 else parts)[-2:]
    else:
        return [r.question]
    prefix='Когда' if re.search('дн|месяц|год|лет|недел',r.unit) or r.answer_format=='date' else 'Сколько '+r.unit
    return [r.question]+[prefix+' '+p.strip(' ,?')+'?' for p in parts if len(p.split())>=3]
work=[]
months='января февраля марта апреля мая июня июля августа сентября октября ноября декабря'.split()
for i,r in enumerate(q.itertuples()):
    if r.answer_format not in ('number','date'):continue
    ix=list(dict.fromkeys((base_ev.iat[i]+' '+extra.iat[i]).split()))[:8]
    if i<len(train):ix=list(dict.fromkeys(ix+r.evidence.split()[:4]))
    for j in ix:
        doc=corpus.loc[int(j)]
        if str(doc.date)>r.asked_at:continue
        d=pd.Timestamp(doc.date)
        prefix=f'Дата сообщения: {d.day} {months[d.month-1]} {d.year} года. '
        context=prefix+doc.text[:6000]
        for k,query in enumerate(questions(r)):
            work.append((i,j,k,query,context,len(prefix)))
work.sort(key=lambda t:len(t[4]))
cache={}
with torch.inference_mode():
    for start in range(0,len(work),12):
        batch=work[start:start+12]
        tokens=tok([r[3] for r in batch],[r[4] for r in batch],return_tensors='pt',padding=True,
                   return_offsets_mapping=True,return_overflowing_tokens=True,stride=75,
                   truncation='only_second',max_length=320)
        offset=tokens.pop('offset_mapping').numpy()
        sample=tokens.pop('overflow_to_sample_mapping').numpy()
        pred=model(**tokens.to('cuda'))
        starts=pred.start_logits.float().cpu().numpy()
        ends=pred.end_logits.float().cpu().numpy()
        for b,rec in enumerate(batch):
            i,j,k,_,_,prefix=rec
            entries={}
            for win in np.flatnonzero(sample==b):
                mask=np.array([s==1 for s in tokens.sequence_ids(int(win))])
                st=starts[win,mask];en=ends[win,mask];points=offset[win,mask,0]-prefix
                if not len(st):continue
                for n,pos in enumerate(points):
                    before=max(0,n-4);after=min(len(en),n+7)
                    # A numeric phrase may cover several wordpieces.
                    joint=st[before:n+1].max()+en[n:after].max()
                    feats=[joint-st.max()-en.max(),st[n]-st.max(),joint-starts[win,0]-ends[win,0],joint]
                    if pos not in entries or feats[0]>entries[pos][0]:entries[pos]=feats
            positions=sorted(entries)
            cache[i,j,k]=(np.array(positions,dtype='i'),np.array([entries[p] for p in positions],dtype='f'))
        if start%1200==0:print(start,len(work),flush=True)
joblib.dump(cache,here/('qa-'+args.model+'-spans.joblib'),compress=3)

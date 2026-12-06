"""Encode overlapping passages of longer posts and store their character offsets."""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel,AutoTokenizer

here=Path(__file__).resolve().parent
base=here.parent
q=pd.concat([pd.read_csv(here/'data'/f'{s}.csv') for s in ('train','test')])
cor=pd.read_parquet(here/'data/corpus.parquet',columns=['text'])
model=AutoModel.from_pretrained(base/'e5-fp16',dtype=torch.float16,local_files_only=True).cuda().eval()
tok=AutoTokenizer.from_pretrained(base/'e5-fp16',local_files_only=True)
strings=['query: '+s for s in q.question]
pieces=[]
for i,text in enumerate(cor.text.fillna('')):
    if len(text)<460:continue
    tokens=list(re.finditer(r'\S+',text))
    if not tokens:continue
    starts=list(range(0,max(1,len(tokens)-18),44))
    if len(starts)>6:
        starts=[starts[k] for k in np.linspace(0,len(starts)-1,6).round().astype(int)]
    for j in starts:
        left=tokens[j].start()
        right=tokens[min(len(tokens)-1,j+71)].end()
        piece=text[left:right]
        if j: piece=text[:65]+' '+piece
        pieces.append((i,left,right))
        strings.append('passage: '+piece)
order=np.argsort([len(s) for s in strings],kind='stable')
v=np.lib.format.open_memmap(here/'passage-embeddings.tmp.npy',mode='w+',dtype='float16',shape=(len(strings),384))
with torch.inference_mode():
    for start in range(0,len(order),32):
        ix=order[start:start+32]
        inp=tok([strings[i] for i in ix],return_tensors='pt',padding=True,truncation=True,max_length=150).to('cuda')
        h=model(**inp).last_hidden_state.float()
        mask=inp.attention_mask[:,:,None]
        v[ix]=torch.nn.functional.normalize((h*mask).sum(1)/mask.sum(1),dim=1).cpu().numpy()
        if start%8192==0:print(start,len(strings),flush=True)
v.flush()
np.save(here/'passage-offsets.npy',np.array(pieces,dtype=np.int32))
(here/'passage-embeddings.tmp.npy').replace(here/'passage-embeddings.npy')

"""Compare contextualized words in a claim and its alternative against the original post."""
import argparse
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
import finetune as ft

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('--threads',type=int,default=5);args=parser.parse_args()
torch.set_num_threads(args.threads);torch.manual_seed(42)
train,test=[pd.read_csv(root/'data'/f'{k}.csv') for k in ('train','test')]
df=pd.concat([train,test],ignore_index=True)
docs=list(dict.fromkeys(df.text));doc_index={s:i for i,s in enumerate(docs)}
texts=[ft.norm(s) for s in docs]+[ft.norm(c) for c in df.claim]
tok=AutoTokenizer.from_pretrained(ft.src,local_files_only=True,use_fast=True)
encoded=tok(texts,max_length=256,truncation=True,return_special_tokens_mask=True,verbose=False)
ids=encoded['input_ids'];valid=[np.asarray(m)==0 for m in encoded['special_tokens_mask']]
del encoded['special_tokens_mask']
model=ft.init_model().bert.eval()
device='cuda' if torch.cuda.is_available() else 'cpu'
if device=='cuda':model=model.half().cuda()
else:model=torch.ao.quantization.quantize_dynamic(model,{torch.nn.Linear},dtype=torch.qint8)
rng=np.random.default_rng(42)
project=torch.as_tensor(rng.normal(size=(768,160)).astype('f')/np.sqrt(160).astype('f'),device=device)
seq=[None]*len(texts)
order=np.argsort([len(i) for i in ids],kind='stable')
with torch.inference_mode():
    for a in range(0,len(order),16):
        ix=order[a:a+16]
        inp=tok.pad([{k:encoded[k][j] for k in encoded} for j in ix],return_tensors='pt').to(device)
        states=model(**inp,output_hidden_states=True).hidden_states
        h=(states[6].float()+states[9].float())@project
        for k,j in enumerate(ix):
            select=valid[j];x=h[k,:len(select)].cpu().numpy()[select]
            if len(x)==0:x=np.zeros((1,h.shape[-1]),dtype='f')
            x-=.65*x.mean(axis=0)
            seq[j]=(x/(np.linalg.norm(x,axis=1,keepdims=True)+1e-7)).astype('f2')
        if a%1280==0:print('context words',a,len(order),flush=True)
tokens=[np.asarray(i)[m] for i,m in zip(ids,valid)]
def report(values):
    if values.size==0:return np.zeros(7)
    return [values.min(),np.quantile(values,.15),np.median(values),values.mean(),np.quantile(values,.85),values.max(),np.mean(values<.5)]
def feature(sim,token_ids,source_ids,mark):
    if not len(token_ids) or not len(source_ids):return np.zeros(46)
    sim=sim.copy()
    # A nearby sequence of matching words identifies which mention the claim refers to.
    neighbors=np.zeros_like(sim);denom=np.zeros_like(sim)
    for shift in (-3,-2,-1,1,2,3):
        for gap in (shift,2*shift):
            if abs(shift)>=len(sim) or abs(gap)>=sim.shape[1]:continue
            src=slice(max(0,shift),len(sim)+min(0,shift));dest=slice(max(0,-shift),len(sim)-max(0,shift))
            s0=slice(max(0,gap),sim.shape[1]+min(0,gap));s1=slice(max(0,-gap),sim.shape[1]-max(0,gap))
            w=1/(abs(shift)*(1+(gap!=shift)))
            neighbors[dest,s1]+=w*sim[src,s0];denom[dest,s1]+=w
    neighbors/=denom.clip(1)
    exact=token_ids[:,None]==source_ids[None,:]
    own=sim.max(1);anchored=(sim+.55*neighbors+.12*exact).max(1)
    best=sim[np.arange(len(sim)),neighbors.argmax(1)]
    near=neighbors[np.arange(len(sim)),sim.argmax(1)]
    return np.r_[report(own),report(anchored),report(own[mark]),report(anchored[mark]),report(best[mark]),report(near[mark]),
                 exact.any(1).mean(),exact[mark].any(1).mean() if mark.any() else 0,len(token_ids),mark.sum()]
features={}
for post,g in df.groupby('text',sort=False):
    d=doc_index[post];si=tokens[d];emb=seq[d].astype('f')
    cc={i:tokens[len(docs)+i] for i in g.index}
    sims={i:seq[len(docs)+i].astype('f')@emb.T for i in g.index}
    for i,c in cc.items():
        matches=[(SequenceMatcher(None,c.tolist(),b.tolist(),autojunk=False),j) for j,b in cc.items() if j!=i]
        best=max(matches,key=lambda a:a[0].ratio()) if matches else None
        own=np.zeros(len(c),dtype=bool)
        if best:
            m,j=best;b=cc[j];other=np.zeros(len(b),dtype=bool)
            for op,l,r,k,h in m.get_opcodes():
                if op!='equal':own[l:r]=True;other[k:h]=True
            alternative=feature(sims[j],b,si,other);ratio=m.ratio()
        else:alternative=np.zeros(46);ratio=0.
        current=feature(sims[i],c,si,own)
        features[i]=np.r_[current,alternative,current-alternative,ratio]
np.save(root/'contextual-match.npy',np.vstack([features[i] for i in range(len(df))]))

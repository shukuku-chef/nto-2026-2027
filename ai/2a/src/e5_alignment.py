"""Align unchanged claim anchors to the post, then score the disputed phrase in the resulting source region."""
from difflib import SequenceMatcher
from pathlib import Path
import os
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
from e5_evidence import initialize
import finetune as ft

root=Path(__file__).resolve().parent
device='cuda' if torch.cuda.is_available() else 'cpu'
if device=='cuda' and 'NTO_E5_FRACTION' in os.environ:torch.cuda.set_per_process_memory_fraction(float(os.environ['NTO_E5_FRACTION']))
ft.seed(42);torch.set_num_threads(2)
net=initialize().eval().to(device)
if device=='cuda':net.half()
tok=AutoTokenizer.from_pretrained(root/'e5-weights',local_files_only=True)
frame=pd.concat([pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test')],ignore_index=True)
posts=list(dict.fromkeys(frame.text));pidx={p:i for i,p in enumerate(posts)}
texts=['passage: '+ft.norm(s) for s in posts]+['query: '+ft.norm(c) for c in frame.claim]
offset=[len('passage: ')]*len(posts)+[len('query: ')]*len(frame)
tokens=tok(texts,return_offsets_mapping=True,truncation=True,max_length=264)
starts=tokens.pop('offset_mapping')
order=np.argsort([len(x) for x in tokens['input_ids']],kind='stable')
wvec=[None]*len(texts);word_ids=[None]*len(texts)
projection=torch.as_tensor(np.random.default_rng(42).normal(size=(384,96)).astype('f')/np.sqrt(96).astype('f'),device=device)
with torch.inference_mode():
    for k in range(0,len(order),16):
        ix=order[k:k+16]
        x=tok.pad([{s:v[i] for s,v in tokens.items()} for i in ix],return_tensors='pt',pad_to_multiple_of=8).to(device)
        h=net(**x,output_hidden_states=True).hidden_states
        v=(h[6].float()+h[10].float())@projection
        for j,i in enumerate(ix):
            select=np.flatnonzero([b>a and b>offset[i] for a,b in starts[i]])
            if not len(select):select=np.array([1])
            z=v[j,select].cpu().numpy()
            z-=.55*z.mean(0)
            wvec[i]=(z/(np.linalg.norm(z,axis=1,keepdims=True)+1e-7)).astype('f2')
            word_ids[i]=np.array(tokens['input_ids'][i])[select]
        if k%2400==0:print('E5 token vectors',k,len(order),flush=True)
del net,tokens,starts;torch.cuda.empty_cache()
def prefix(scores):
    n,m=scores.shape;dp=np.zeros((n+1,m+1),dtype='f')
    for i in range(n):
        dp[i+1,0]=dp[i,0]-.30
        match=dp[i,:-1]+scores[i]
        # Free passage boundaries and a small linear cost for intervening source tokens.
        jj=np.arange(m,dtype='f')
        val=np.maximum.accumulate(match+.035*jj)-.035*jj
        dp[i+1,1:]=np.maximum(dp[i,1:]-.30,val)
    return dp
def stats(v):
    if not len(v):return np.zeros(6)
    return np.array([np.mean(v),np.min(v),np.max(v),np.median(v),np.quantile(v,.20),np.quantile(v,.80)])
def metrics(n,p,sim,mark):
    exact=n[:,None]==p[None,:]
    score=2.8*(sim-.50)+1.25*exact
    use=np.flatnonzero(mark)
    if not len(use):use=np.argsort(sim.max(1))[:min(3,len(n))]
    anchor=score.copy();anchor[use]=-.25
    f=prefix(anchor);rev=prefix(anchor[::-1,::-1]);m=len(p)
    own=[];global_best=[];gap=[];entropy=[];binary=[];relative=[];contrast=[]
    for i in use:
        region=f[i,:m]+rev[len(n)-i-1,:m][::-1]
        region-=region.max()
        likelihood=np.exp(1.4*region);likelihood/=likelihood.sum()
        local=(region>=-1.5)
        at_peak=int(region.argmax())
        cov=sim[i]
        own.append(float(likelihood@cov));global_best.append(float(cov.max()))
        gap.append(float((cov+.16*region).max()));contrast.append(float(cov[local].max()-cov.max()))
        entropy.append(float(-np.sum(likelihood*np.log(likelihood.clip(1e-8)))/np.log(max(2,m))))
        binary.append(float(np.sum(likelihood*exact[i])));relative.append(float(cov[at_peak]))
    best=prefix(score)[-1,-1];without=f[-1,-1]
    return np.r_[stats(own),stats(gap),stats(relative),stats(binary),stats(global_best),stats(contrast),stats(entropy),best/len(n),(best-without)/len(use),len(use)/len(n)]
out={}
for post,g in frame.groupby('text',sort=False):
    di=pidx[post];p=word_ids[di];pv=wvec[di].astype('f')
    for i in g.index:
        a=word_ids[len(posts)+i]
        j=max((k for k in g.index if k!=i),key=lambda k:SequenceMatcher(None,a,word_ids[len(posts)+k],autojunk=False).ratio(),default=None)
        b=word_ids[len(posts)+j] if j is not None else np.array([],dtype=int)
        m=SequenceMatcher(None,a,b,autojunk=False);mask=np.zeros(len(a),bool)
        if m.ratio()>.40:
            for op,l,h,_,_ in m.get_opcodes():
                if op!='equal':mask[l:h]=True
        sim=wvec[len(posts)+i].astype('f')@pv.T
        out[i]=metrics(a,p,sim,mask)
features=np.stack([out[i] for i in frame.index])
np.save(root/'e5-alignment.npy',features)
print('E5 monotone alignment done',features.shape,flush=True)

"""Interrogate the same frozen NLI model on evidence windows and counterfactual controls."""
from difflib import SequenceMatcher
from pathlib import Path
import os
import re
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer
import finetune as ft
from transfer_edits import spans

root=Path(__file__).resolve().parent
tr,te=[pd.read_csv(root/'data'/f'{p}.csv') for p in ('train','test')]
frame=pd.concat([tr,te],ignore_index=True)
backbone=os.getenv('NTO_PROBE_MODEL','rubert')
if backbone not in {'rubert','modern'}:raise ValueError(backbone)
weights=root/'modern-weights' if backbone=='modern' else ft.src
tok=AutoTokenizer.from_pretrained(weights,local_files_only=True)
torch.set_num_threads(3);ft.seed(42)
device='cuda' if torch.cuda.is_available() else 'cpu'
if backbone=='modern':
    from transformers import AutoConfig,AutoModelForSequenceClassification
    from compact import restore
    cfg=AutoConfig.from_pretrained(weights,local_files_only=True)
    cfg.reference_compile=False;cfg._attn_implementation='sdpa'
    model=AutoModelForSequenceClassification.from_config(cfg)
    model.load_state_dict(restore(weights/'modern-int4.safetensors'))
    model.eval()
else:model=ft.init_model().eval()
if device=='cuda':model=model.half().to(device)
else:model=torch.ao.quantization.quantize_dynamic(model,{torch.nn.Linear},dtype=torch.qint8)
keys={};rows={}
def add(a,b):
    pair=(ft.norm(a),ft.norm(b))
    if pair not in keys:keys[pair]=len(keys)
    return keys[pair]
for post,g in frame.groupby('text',sort=False):
    parts=[s.strip() for s in re.split(r'(?<=[.!?;])\s+|\n+',post) if s.strip()] or [post]
    split=[]
    for s in parts:
        ws=s.split()
        if len(ws)<=48:split.append(s)
        else:split.extend(' '.join(ws[k:k+44]) for k in range(0,len(ws)-10,30))
    parts=split;stem=[ft.stem(p) for p in parts]
    tokens={i:spans(c) for i,c in g.claim.items()}
    for i,claim in g.claim.items():
        a=[v[0] for v in tokens[i]]
        j=max((j for j in g.index if j!=i),key=lambda j:SequenceMatcher(None,a,[v[0] for v in tokens[j]],autojunk=False).ratio(),default=None)
        own=[];alt=[];masked=claim
        if j is not None:
            b=[v[0] for v in tokens[j]];match=SequenceMatcher(None,a,b,autojunk=False)
            if match.ratio()>=.46:
                for op,l,h,k,z in reversed(match.get_opcodes()):
                    if op=='equal':continue
                    if h>l:
                        lo=tokens[i][l][1];hi=tokens[i][h-1][2]
                        own.insert(0,claim[lo:hi]);masked=masked[:lo]+'[MASK]'+masked[hi:]
                    if z>k:alt.insert(0,g.claim[j][tokens[j][k][1]:tokens[j][z-1][2]])
        q=ft.stem(masked);details=ft.stem(' '.join(own+alt))
        rank=sorted(range(len(parts)),key=lambda k:(len(q&stem[k])+1.2*len(details&stem[k]))/(3+len(stem[k]))**.30,reverse=True)
        focus=' '.join(parts[k] for k in sorted(rank[:3]))
        best=rank[0]
        source=' '.join(parts[max(0,best-1):best+2])
        inverse=focus
        for s,t in zip(own,alt):
            if len(s)>1 and len(t)>1:
                pat=r'(?<!\w)'+re.escape(s)+r'(?!\w)'
                if re.search(pat,inverse,re.I) and not re.search(r'(?<!\w)'+re.escape(t)+r'(?!\w)',inverse,re.I):
                    inverse=re.sub(pat,lambda _:t,inverse,flags=re.I)
        candidates=[parts[k] for k in rank[:3]]
        ids=[add(focus,claim),add(source,claim),add(focus,masked),add(inverse,claim),add(claim,focus)]
        ids.extend(add(c,claim) for c in candidates)
        rows[i]=(ids,len(candidates))
pairs=list(keys);print('frozen probe input pairs',len(pairs),flush=True)
enc=tok([x[0] for x in pairs],[x[1] for x in pairs],truncation=True,max_length=216)
order=np.argsort([len(v) for v in enc['input_ids']],kind='stable')
raw=np.zeros((len(pairs),3),dtype='f')
with torch.inference_mode():
    for start in range(0,len(order),16):
        ix=order[start:start+16]
        x=tok.pad([{k:v[j] for k,v in enc.items()} for j in ix],return_tensors='pt').to(device)
        if backbone=='modern':x.pop('token_type_ids',None)
        scores=model(**x).logits.float()
        if not torch.isfinite(scores).all():raise ValueError('Nonfinite probe scores')
        raw[ix]=scores.cpu().numpy()
        if start%3200==0:print('probes',start,len(order),flush=True)
out=[]
for i in range(len(frame)):
    ids,n=rows[i];scores=raw[ids];windows=scores[5:]
    feat=[scores[:5].flatten(),scores[0]-scores[2],scores[0]-scores[3],windows.max(0),windows.min(0),windows.mean(0),
          windows[np.argmax(windows[:,0]-windows[:,1])],windows[np.argmax(windows[:,1]-windows[:,2])],np.array([n])]
    out.append(np.concatenate(feat))
output='modern-passages.npy' if backbone=='modern' else 'frozen-probes.npy'
np.save(root/output,np.asarray(out))
print('frozen probes finished',np.shape(out),flush=True)

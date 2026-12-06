"""Measure whether a fitted verifier changes its mind when the disputed source evidence changes."""
from pathlib import Path
from difflib import SequenceMatcher
import gc
import os
import re

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_model
from sklearn.model_selection import StratifiedGroupKFold

import finetune as ft
from modern_verify import device,initialize,tok,tr,te,y
from transfer_edits import spans

root=Path(__file__).resolve().parent
folder=Path(os.getenv('NTO_TTA_CHECKPOINTS',str(root/'trained-strict')))
original=Path(os.getenv('NTO_TTA_RAW_FOLDS',str(root)))
prefix=os.getenv('NTO_TTA_CKPT_PREFIX','')
frame=pd.concat([tr,te],ignore_index=True)
def swap_once(text,first,second):
    if first==second or not first or not second or any(len(s)>42 or '⟦' in s for s in (first,second)):return text,False
    patterns=[r'(?<!\w)'+re.escape(s)+r'(?!\w)' for s in (first,second)]
    counts=[len(re.findall(p,text,flags=re.I)) for p in patterns]
    if sorted(counts)!=[0,1]:return text,False
    selected=0 if counts[0] else 1
    return re.sub(patterns[selected],lambda _: (second if selected==0 else first),text,count=1,flags=re.I),True
def make_views():
    rows=[None]*len(frame)
    flags=np.zeros((len(frame),2),dtype=np.float32)
    for doc,g in frame.groupby('text',sort=False):
        words={i:[v[0] for v in spans(c)] for i,c in g.claim.items()}
        sentences=[s.strip() for s in re.split(r'(?<=[.!?;])\s+|\n+',doc) if s.strip()] or [doc]
        for i,claim in g.claim.items():
            a=words[i]
            b=max((v for j,v in words.items() if j!=i),key=lambda v:SequenceMatcher(None,a,v,autojunk=False).ratio(),default=[])
            seq=SequenceMatcher(None,a,b,autojunk=False)
            changes=[(l,h,u,v) for tag,l,h,u,v in seq.get_opcodes() if tag!='equal'] if seq.ratio()>=.45 else []
            first=' '.join(t for l,h,u,v in changes for t in a[l:h])
            second=' '.join(t for l,h,u,v in changes for t in b[u:v])
            cue=(' Варианты детали: '+first+' / '+second+'.') if first or second else ''
            claim_view=ft.norm(claim+cue)
            anchor=ft.stem(claim);contrast=ft.stem(first+' '+second)
            best=max(range(len(sentences)),key=lambda j:len(ft.stem(sentences[j])&anchor)+2*len(ft.stem(sentences[j])&contrast))
            remaining=' '.join(s for j,s in enumerate(sentences) if j!=best)
            adjusted,ok=swap_once(doc,first,second) if len(changes)==1 else (doc,False)
            flags[i]=[ok,bool(remaining)]
            rows[i]=[('Нет сообщения.',claim_view),(ft.norm(ft.context(remaining,claim)) or 'Нет сообщения.',claim_view),
                     (ft.norm(ft.context(adjusted,claim)),claim_view)]
    return rows,flags
def encode(rows):
    a,b=zip(*rows)
    t=tok(list(a),list(b),max_length=232,truncation=True)
    return [{k:v[i] for k,v in t.items() if k!='token_type_ids'} for i in range(len(a))]
def predict(net,inputs):
    out=[]
    with torch.inference_mode():
        for j in range(0,len(inputs),6):
            x=tok.pad(inputs[j:j+6],return_tensors='pt',pad_to_multiple_of=8).to(device)
            with torch.autocast(device,enabled=device=='cuda'):
                v=net(**x).logits.float().softmax(1)
            if not torch.isfinite(v).all():raise FloatingPointError('Nonfinite intervention logits')
            out.append(v.cpu().numpy())
    return np.vstack(out)
ft.seed(42)
views,flags=make_views()
n=len(tr);total=len(frame);test_ix=np.arange(n,total)
oof=np.zeros((n,20),dtype=np.float32);tests=[]
for fold,(_,held) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,y,tr.text)):
    cache=root/f'interventions-fold-{fold}.npz'
    if cache.exists():
        with np.load(cache) as z:oof[held]=z['valid'];tests.append(z['test'])
        continue
    net=initialize();load_model(net,folder/f'{prefix}modern-fold-{fold}-epoch-5.safetensors',strict=True);net.eval()
    ix=np.r_[held,test_ix]
    with np.load(original/f'modern-fold-{fold}.npz') as z:raw=np.vstack((z['valid'],z['test']))
    alt=[]
    for k in range(3):
        selected=np.flatnonzero(flags[ix,0]) if k==2 else np.arange(len(ix))
        p=raw.copy()
        if len(selected):p[selected]=predict(net,encode([views[ix[i]][k] for i in selected]))
        alt.append(p)
    logs=lambda x:np.log(x.clip(1e-6))
    features=np.column_stack([*alt,*[logs(raw)-logs(p) for p in alt],flags[ix]]).astype(np.float32)
    assert features.shape==(len(ix),20)
    oof[held]=features[:len(held)];pred=features[len(held):];tests.append(pred)
    np.savez(cache,valid=oof[held],test=pred)
    print('Evidence controls fold',fold,'held',len(held),'unique edits',int(flags[held,0].sum()),flush=True)
    del net;gc.collect();torch.cuda.empty_cache()
np.save(root/'modern-interventions.npy',np.vstack([oof,np.mean(tests,axis=0)]))
print('Evidence controls complete',total,flush=True)

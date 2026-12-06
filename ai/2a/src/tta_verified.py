"""Evaluate held-out claims under independent evidence views of the same trained ModernBERT."""
from difflib import SequenceMatcher
from pathlib import Path
import gc
import os
import re

import numpy as np
import pandas as pd
import torch
from safetensors.torch import load_model
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

import finetune as ft
from modern_verify import device, initialize, prepare, tok, tr, te, y
from window_view import evidence_window

root=Path(__file__).resolve().parent
checkpoints=Path(os.getenv('NTO_TTA_CHECKPOINTS',str(root/'trained-strict')))
original=Path(os.getenv('NTO_TTA_RAW_FOLDS',str(root)))
ckprefix=os.getenv('NTO_TTA_CKPT_PREFIX','')
def collect(net,view,held,test):
    def predict(rows):
        batch=int(os.getenv('NTO_TTA_BATCH','4'))
        net.eval();values=[]
        with torch.inference_mode():
            for offset in range(0,len(rows),batch):
                x=tok.pad(rows[offset:offset+batch],return_tensors='pt',pad_to_multiple_of=8).to(device)
                with torch.autocast(device,enabled=device=='cuda'):
                    p=net(**x).logits.float().softmax(1)
                if not torch.isfinite(p).all():raise FloatingPointError('Nonfinite alternate-view score')
                values.append(p.cpu().numpy())
        return np.vstack(values)
    return predict([view[i] for i in held]),predict(test)
ft.seed(42)
_,plain=prepare(tr);_,ptest=prepare(te)
local=evidence_window(tr,tok);local_test=evidence_window(te,tok)
raw=np.zeros((3,len(tr),3));test_all=[]
for fold,(_,held) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,y,tr.text)):
    cache=root/f'modern-tta-fold-{fold}.npz'
    if cache.is_file():
        with np.load(cache) as z:
            raw[:,held]=z['valid'];test_all.append(z['test'])
        continue
    valid=[];test=[]
    for epoch in (4,5):
        model=initialize()
        ckpt=checkpoints/f'{ckprefix}modern-fold-{fold}-epoch-{epoch}.safetensors'
        load_model(model,ckpt,strict=True)
        p,pt=collect(model,plain,held,ptest)
        l,lt=collect(model,local,held,local_test)
        valid.append(np.stack([p,l]));test.append(np.stack([pt,lt]))
        del model;gc.collect();torch.cuda.empty_cache()
    with np.load(original/f'modern-fold-{fold}.npz') as source:
        v=np.concatenate([source['valid'][None],np.mean(valid,axis=0)])
        t=np.concatenate([source['test'][None],np.mean(test,axis=0)])
    raw[:,held]=v;test_all.append(t)
    np.savez(cache,valid=v,test=t)
    print('TTA fold',fold,'rows',len(held),'macro-F1 rich/plain/window',[round(100*f1_score(y[held],p.argmax(1),average='macro'),4) for p in v],flush=True)
pred=np.mean(test_all,axis=0)
weights=np.array([.5,.25,.25])
np.savez(root/'modern-tta-views.npz',train=raw,test=pred)
oof=np.einsum('m,mnc->nc',weights,raw)
np.savez(root/'modern-tta-probs.npz',train=oof,test=np.einsum('m,mnc->nc',weights,pred))
print('TTA raw, mixture',100*f1_score(y,raw[0].argmax(1),average='macro'),100*f1_score(y,oof.argmax(1),average='macro'),flush=True)

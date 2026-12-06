"""Adapt a bilingual NLI encoder to identify the supported side of minimal edits."""
from difflib import SequenceMatcher
from pathlib import Path
import gc
import os
import re

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoConfig,AutoModelForSequenceClassification,AutoTokenizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

import finetune as ft
from augment import augment
from compact import restore
from transfer_edits import spans

root=Path(__file__).resolve().parent
weights=root/'bilingual-weights'
train,test=[pd.read_csv(root/'data'/f'{part}.csv') for part in ('train','test')]
classes=['supported','contradicted','not_stated']
y=pd.Categorical(train.label,categories=classes).codes.astype(int)
tok=AutoTokenizer.from_pretrained(weights,local_files_only=True)
device='cuda' if torch.cuda.is_available() else 'cpu'
batch_size=int(os.getenv('NTO_BILINGUAL_BATCH','4'))
accumulate=max(1,round(16/batch_size))

def encode(frame):
    result={}
    for post,g in frame.groupby('text',sort=False):
        aliases={}
        def replace(match):
            key=match.group()
            if key not in aliases:aliases[key]='объект '+str(len(aliases)+1)
            return aliases[key]
        source=re.sub('⟦[^⟧]+⟧',replace,post)
        claims={i:re.sub('⟦[^⟧]+⟧',replace,c) for i,c in g.claim.items()}
        terms={i:[w[0] for w in spans(c)] for i,c in claims.items()}
        for i,c in claims.items():
            a=terms[i]
            b=max((v for j,v in terms.items() if j!=i),key=lambda v:SequenceMatcher(None,a,v,autojunk=False).ratio(),default=[])
            aligned=SequenceMatcher(None,a,b,autojunk=False)
            left=[];right=[]
            if aligned.ratio()>=.48:
                for op,l,h,k,z in aligned.get_opcodes():
                    if op!='equal':left+=a[l:h];right+=b[k:z]
            second=c
            if left or right:
                second+=' Детали: '+' '.join(left)+'. Альтернатива: '+' '.join(right)+'.'
            result[i]=(ft.context(source,c+' '+' '.join(right)),second)
    ordered=[result[i] for i in frame.index]
    tokens=tok([x[0] for x in ordered],[x[1] for x in ordered],truncation=True,max_length=256)
    return [{k:v[i] for k,v in tokens.items()} for i in range(len(frame))]

class Adapter(nn.Module):
    def __init__(self,layer):
        super().__init__()
        self.layer=layer
        self.down=nn.Linear(layer.in_features,12,bias=False)
        self.up=nn.Linear(12,layer.out_features,bias=False)
        nn.init.zeros_(self.up.weight)
    def forward(self,x):
        return self.layer(x)+2*self.up(self.down(x.float())).to(x.dtype)

def initialize():
    cfg=AutoConfig.from_pretrained(weights,local_files_only=True)
    with torch.device('meta'):model=AutoModelForSequenceClassification.from_config(cfg)
    state=restore(weights/'bilingual-int4.safetensors')
    for k,w in list(state.items()):
        if w.is_floating_point():state[k]=w.half()
    missing,extra=model.load_state_dict(state,strict=False,assign=True)
    assert not missing and all(k.endswith(('token_type_ids','position_ids')) for k in extra),(missing,extra)
    for layer in model.modules():
        for k,v in list(layer.named_buffers(recurse=False)):
            if v.is_meta:
                if k=='position_ids':setattr(layer,k,torch.arange(v.shape[-1]).expand(v.shape))
                elif k=='token_type_ids':setattr(layer,k,torch.zeros(v.shape,dtype=torch.long))
                else:raise ValueError(k)
    del state
    model.requires_grad_(False)
    for layer in model.roberta.encoder.layer:
        module=layer.attention.self
        for key in ['query','value']:
            setattr(module,key,Adapter(getattr(module,key)))
    model.classifier.float().requires_grad_(True)
    return model.to(device)

def collate(rows):
    seq,label=zip(*rows)
    return tok.pad(seq,return_tensors='pt',pad_to_multiple_of=8).to(device),torch.tensor(label,device=device)
def predict(net,rows):
    net.eval();pred=[]
    with torch.inference_mode():
        for x,_ in DataLoader([(v,0) for v in rows],batch_size=batch_size*2,collate_fn=collate):
            with torch.autocast(device,enabled=device=='cuda'):scores=net(**x).logits[:,[2,0,1]]
            p=scores.float().softmax(1)
            if not torch.isfinite(p).all():raise ArithmeticError('Nonfinite held probabilities')
            pred.append(p.cpu().numpy())
    return np.concatenate(pred)

original=encode(train);test_rows=encode(test)
oof=np.zeros((len(train),3));predictions=[]
for fold,(fit,held) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(train,y,train.text)):
    ft.seed(1242+fold);cache=root/f'bilingual-fold-{fold}.npz'
    if cache.exists():
        v=np.load(cache);oof[held]=v['valid'];predictions.append(v['test']);continue
    synthetic=augment(train.iloc[fit]).reset_index(drop=True)
    extra=encode(synthetic);extra_labels=pd.Categorical(synthetic.label,categories=classes).codes
    rows=[(original[i],int(y[i])) for i in fit]+[(a,int(b)) for a,b in zip(extra,extra_labels)]
    loader=DataLoader(rows,batch_size=batch_size,shuffle=True,collate_fn=collate)
    net=initialize()
    params=[p for p in net.roberta.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW([{'params':params,'lr':1.2e-4},{'params':net.classifier.parameters(),'lr':3e-5}],weight_decay=.01)
    steps=5*((len(loader)+accumulate-1)//accumulate)
    schedule=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda k:min((k+1)/max(1,.06*steps),max(.1,(steps-k)/(.94*steps))))
    scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda')
    valid=[];test_pred=[]
    for epoch in range(5):
        net.train();optimizer.zero_grad(set_to_none=True)
        for k,(x,labels) in enumerate(loader):
            with torch.autocast(device,enabled=device=='cuda'):
                logits=net(**x).logits[:,[2,0,1]]
                loss=nn.functional.cross_entropy(logits,labels,label_smoothing=.02)
            scaler.scale(loss/accumulate).backward()
            if (k+1)%accumulate==0 or k+1==len(loader):
                scaler.unscale_(optimizer);nn.utils.clip_grad_norm_([p for p in net.parameters() if p.requires_grad],1)
                previous=scaler.get_scale();scaler.step(optimizer);scaler.update();optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale()>=previous:schedule.step()
        v=predict(net,[original[i] for i in held])
        print('bilingual',fold,epoch+1,'F1',f1_score(y[held],v.argmax(1),average='macro'),flush=True)
        if epoch>=3:valid.append(v);test_pred.append(predict(net,test_rows))
    v=np.mean(valid,0);t=np.mean(test_pred,0);oof[held]=v;predictions.append(t)
    np.savez(cache,valid=v,test=t)
    del net,optimizer,schedule,params;gc.collect();torch.cuda.empty_cache()
np.savez(root/'bilingual-probs.npz',train=oof,test=np.mean(predictions,axis=0))
print('bilingual grouped OOF',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)

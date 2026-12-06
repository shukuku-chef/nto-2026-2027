"""Combine NLI on the full post with NLI on passages retrieved for the changed detail."""
from difflib import SequenceMatcher
from pathlib import Path
import gc
import math
import re

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from transformers import AutoTokenizer

import finetune as ft
from augment import augment
from relation import words

root=Path(__file__).resolve().parent
tr,te=[pd.read_csv(root/'data'/f'{p}.csv') for p in ('train','test')]
classes=['supported','contradicted','not_stated']
y=pd.Categorical(tr.label,categories=classes).codes.astype(int)
device='cuda' if torch.cuda.is_available() else 'cpu'
tok=AutoTokenizer.from_pretrained(ft.src,local_files_only=True)
def stems(s):
    return {w[:5] for w in words(s) if len(w)>2 or w.isdecimal()}
def make_rows(frame):
    rows={}
    for doc,g in frame.groupby('text',sort=False):
        parts=[p.strip() for p in re.split(r'(?<=[.!?;])\s+|\n+',doc) if p.strip()] or [doc]
        # A long paragraph is broken into overlapping token windows before scoring.
        pieces=[]
        for part in parts:
            ws=part.split()
            if len(ws)<=58:pieces.append(part)
            else:pieces.extend(' '.join(ws[k:k+50]) for k in range(0,len(ws)-12,32))
        cand=pieces+[' '.join(pieces[i:i+2]) for i in range(len(pieces)-1)]
        stems_of=[stems(s) for s in cand]
        toks={i:words(c) for i,c in g.claim.items()}
        for i,c in g.claim.items():
            seq=toks[i];a=stems(c)
            alt=max((v for j,v in toks.items() if j!=i),key=lambda v:SequenceMatcher(None,seq,v,autojunk=False).ratio(),default=[])
            m=SequenceMatcher(None,seq,alt,autojunk=False);left=[];right=[];anchors=[]
            if m.ratio()>=.45:
                for op,l,h,k,z in m.get_opcodes():
                    if op!='equal':
                        left.extend(seq[l:h]);right.extend(alt[k:z])
                        anchors.extend(seq[max(0,l-4):l]+seq[h:h+4])
            shared=stems(' '.join(anchors));edited=stems(' '.join(left+right))
            def relevance(j):
                p=stems_of[j]
                return (len(a&p)+1.4*len(shared&p)+.8*len(edited&p))/max(1,len(p))**.32
            best=max(range(len(cand)),key=relevance)
            detail=' / '.join((' '.join(left),' '.join(right))) if left or right else ''
            c1=ft.norm(c);c2=c1+(' [SEP] '+ft.norm(detail) if detail else '')
            rows[i]=(ft.norm(ft.context(doc,c)),c1,ft.norm(cand[best]),c2,
                     [len(a&stems_of[best])/max(1,len(a)),len(edited&stems_of[best])/max(1,len(edited)),m.ratio(),math.log1p(len(cand))/3])
    batch=[rows[i] for i in frame.index]
    first=tok([r[0] for r in batch],[r[1] for r in batch],truncation=True,max_length=240)
    second=tok([r[2] for r in batch],[r[3] for r in batch],truncation=True,max_length=176)
    return [({k:v[i] for k,v in first.items()},{k:v[i] for k,v in second.items()},row[4]) for i,row in enumerate(batch)]
def collate(rows):
    examples,target=zip(*rows)
    enc=[x[0] for x in examples]+[x[1] for x in examples]
    return tok.pad(enc,return_tensors='pt',pad_to_multiple_of=8).to(device),torch.tensor([x[2] for x in examples],device=device),torch.tensor(target,device=device)
class Verifier(nn.Module):
    def __init__(self):
        super().__init__();self.net=ft.init_model()
        self.project=nn.Linear(768,128)
        self.gate=nn.Sequential(nn.Linear(128*3+4,128),nn.GELU(),nn.LayerNorm(128),nn.Linear(128,3))
        nn.init.zeros_(self.gate[-1].weight);nn.init.zeros_(self.gate[-1].bias)
    def forward(self,enc,features):
        h=self.net.bert(**enc).pooler_output
        p,q=self.net.classifier(self.net.dropout(h)).chunk(2)
        a,b=self.project(h).chunk(2)
        gate=self.gate(torch.cat((a,b,a-b,features),axis=1)).sigmoid()
        return p*gate+q*(1-gate),p,q
def predict(net,rows):
    net.eval();out=[]
    with torch.inference_mode():
        for enc,feat,_ in DataLoader([(r,0) for r in rows],collate_fn=collate,batch_size=12):
            with torch.autocast(device,enabled=device=='cuda'):z=net(enc,feat)[0]
            out.append(z.float().softmax(1).cpu().numpy())
    return np.concatenate(out)
all_tr=make_rows(tr);all_te=make_rows(te);oof=np.zeros((len(tr),3));tests=[]
for fold,(fit,held) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,y,tr.text)):
    ft.seed(1442+fold);path=root/f'evidence-fold-{fold}.npz'
    if path.exists():
        z=np.load(path);oof[held]=z['valid'];tests.append(z['test']);continue
    synth=augment(tr.iloc[fit]).reset_index(drop=True)
    data=[(all_tr[i],int(y[i])) for i in fit]+list(zip(make_rows(synth),pd.Categorical(synth.label,categories=classes).codes.astype(int)))
    loader=DataLoader(data,batch_size=8,collate_fn=collate,shuffle=True)
    net=Verifier().to(device)
    opt=torch.optim.AdamW([{'params':net.net.parameters(),'lr':1.6e-5},{'params':list(net.project.parameters())+list(net.gate.parameters()),'lr':6e-5}],weight_decay=.01)
    steps=4*((len(loader)+1)//2)
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min((k+1)/max(1,steps*.06),max(.1,(steps-k)/(.94*steps))))
    scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda');vv=[];tt=[]
    for epoch in range(4):
        net.train();opt.zero_grad(set_to_none=True)
        for k,(enc,feat,label) in enumerate(loader):
            with torch.autocast(device,enabled=device=='cuda'):
                z,p,q=net(enc,feat)
                loss=nn.functional.cross_entropy(z,label,label_smoothing=.02)+.2*nn.functional.cross_entropy(p,label)+.1*nn.functional.cross_entropy(q,label)
            scaler.scale(loss/2).backward()
            if (k+1)%2==0 or k+1==len(loader):
                scaler.unscale_(opt);nn.utils.clip_grad_norm_(net.parameters(),1)
                scale=scaler.get_scale();scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
                if scaler.get_scale()>=scale:sch.step()
        v=predict(net,[all_tr[i] for i in held]);print('evidence',fold,'epoch',epoch+1,'F1',f1_score(y[held],v.argmax(1),average='macro'),flush=True)
        if epoch>=2:vv.append(v);tt.append(predict(net,all_te))
    v=np.mean(vv,0);t=np.mean(tt,0);oof[held]=v;tests.append(t);np.savez(path,valid=v,test=t)
    del net,opt,sch,scaler;gc.collect();torch.cuda.empty_cache()
np.savez(root/'evidence-probs.npz',train=oof,test=np.mean(tests,0))
print('evidence grouped OOF',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)

"""Verify each claim in isolation, then compare its evidence with peers from the same post."""
from pathlib import Path
from difflib import SequenceMatcher
import gc
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from transformers import AutoTokenizer
from augment import augment
import finetune as ft

root=Path(__file__).resolve().parent
tr,te=[pd.read_csv(root/'data'/f'{s}.csv',dtype=str) for s in ('train','test')]
classes=np.array(['supported','contradicted','not_stated'])
y=pd.Categorical(tr.label,categories=classes).codes.astype(int)
tok=AutoTokenizer.from_pretrained(ft.src,local_files_only=True)
dev='cuda' if torch.cuda.is_available() else 'cpu'
def group_inputs(frame):
    rows=[]
    for post,g in frame.groupby('text',sort=False):
        g=g.sort_values('claim',kind='stable');claims=g.claim.tolist();m=len(g)
        words=[c.lower().split() for c in claims]
        sims=np.eye(m,dtype='f')
        for i in range(m):
            for j in range(i):
                sims[i,j]=sims[j,i]=SequenceMatcher(None,words[i],words[j],autojunk=False).ratio()
        second=[]
        for i,c in enumerate(claims):
            text=ft.norm(c)
            if m>1:
                nearest=int(np.argmax(sims[i]-np.eye(m)[i]*2))
                if sims[i,nearest]>.45:
                    cmp=SequenceMatcher(None,words[i],words[nearest],autojunk=False)
                    left=[];right=[]
                    for op,l,h,k,v in cmp.get_opcodes():
                        if op!='equal':left.extend(words[i][l:h]);right.extend(words[nearest][k:v])
                    text+=' [SEP] '+ft.norm(' '.join(left))+' / '+ft.norm(' '.join(right))
            second.append(text)
        t=tok([ft.norm(ft.context(post,c)) for c in claims],second,truncation=True,max_length=216)
        enc=[{key:t[key][i] for key in t} for i in range(m)]
        lab=pd.Categorical(g.label,categories=classes).codes.astype(int) if 'label' in g else np.full(m,-1)
        rows.append((enc,sims,lab,g.index.to_numpy()))
    return rows
base=group_inputs(tr);testset=group_inputs(te)
def collate(groups):
    enc=[item for tokens,_,_,_ in groups for item in tokens]
    inp=tok.pad(enc,return_tensors='pt',pad_to_multiple_of=8).to(dev)
    sizes=[len(tokens) for tokens,_,_,_ in groups];S=len(enc)
    sim=np.full((S,S),-1.,dtype='f');a=0
    for _,s,_,_ in groups:
        b=a+len(s);sim[a:b,a:b]=s;a=b
    lab=np.concatenate([g[2] for g in groups]);ids=np.concatenate([g[3] for g in groups])
    return inp,torch.as_tensor(sim,device=dev),torch.as_tensor(lab,device=dev),ids,sizes
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.nli=ft.init_model()
        self.proj=nn.Sequential(nn.Linear(768,160),nn.GELU(),nn.LayerNorm(160))
        self.head=nn.Sequential(nn.Linear(160*4+4,192),nn.GELU(),nn.LayerNorm(192),nn.Dropout(.12),nn.Linear(192,3))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,inp,sim):
        h=self.nli.bert(**inp).pooler_output
        logit=self.nli.classifier(self.nli.dropout(h))
        z=self.proj(h);n=len(z)
        eye=torch.eye(n,dtype=torch.bool,device=z.device)
        near=(sim>=0)&~eye
        weights=torch.exp(7*(sim-1))*near
        den=weights.sum(1,keepdim=True)
        weights=weights/den.clamp_min(1e-6)
        other=weights.to(z.dtype)@z
        same=(sim>=0).float();mean=(same/same.sum(1,keepdim=True)).to(z.dtype)@z
        cues=torch.stack((sim.masked_fill(~near,0).amax(1),den.flatten(),same.sum(1)/6,near.any(1).float()),dim=1)
        learned=self.head(torch.cat([z,z-other,z*other,z-mean,cues],dim=1))
        return logit+learned
def infer(net,rows,size):
    result=np.zeros((size,3));net.eval()
    with torch.inference_mode():
        for inp,s,_,ids,_ in DataLoader(rows,batch_size=8,collate_fn=collate):
            with torch.autocast(dev,enabled=dev=='cuda'):z=net(inp,s)
            result[ids]=z.float().softmax(1).cpu().numpy()
    return result
oof=np.zeros((len(tr),3));tests=[]
for fold,(fit,held) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,y,tr.text)):
    ft.seed(642+fold)
    path=root/f'set-fold-{fold}.npz'
    if path.exists():
        blob=np.load(path);oof[held]=blob['valid'];tests.append(blob['test']);continue
    is_fit=set(fit);is_held=set(held)
    real=[g for g in base if g[3][0] in is_fit]
    valid=[g for g in base if g[3][0] in is_held]
    synth=augment(tr.iloc[fit]).reset_index(drop=True)
    data=real+group_inputs(synth)
    net=Model().to(dev)
    opt=torch.optim.AdamW([{'params':net.nli.parameters(),'lr':1.7e-5},{'params':[p for n,p in net.named_parameters() if not n.startswith('nli.')],'lr':7e-5}],weight_decay=.01)
    loader=DataLoader(data,batch_size=5,shuffle=True,collate_fn=collate)
    steps=5*len(loader)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min((k+1)/max(1,.06*steps),max(.12,(steps-k)/(.94*steps))))
    scaler=torch.amp.GradScaler('cuda',enabled=dev=='cuda');vv=[];tt=[]
    for epoch in range(5):
        net.train()
        for inp,s,lab,_,sizes in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev,enabled=dev=='cuda'):
                logits=net(inp,s);pr=logits.float().softmax(1)
                margin=logits[:,0]-logits[:,1]
                pair=(lab[:,None]==0)&(lab[None,:]==1)&(s>=.42)
                relative=nn.functional.softplus(1-(margin[:,None]-margin[None,:]))
                count_error=pr-nn.functional.one_hot(lab,3).float()
                group_loss=torch.stack([chunk.sum(0).square().mean()/len(chunk) for chunk in count_error.split(sizes)]).mean()
                loss=nn.functional.cross_entropy(logits,lab,label_smoothing=.015)+.16*(relative*pair).sum()/pair.sum().clamp_min(1)+.15*group_loss
            scaler.scale(loss).backward();scaler.unscale_(opt);nn.utils.clip_grad_norm_(net.parameters(),1.)
            scale=scaler.get_scale();scaler.step(opt);scaler.update()
            if scaler.get_scale()>=scale:sched.step()
        v=infer(net,valid,len(tr))[held]
        print('set fold',fold,'epoch',epoch+1,'F1',f1_score(y[held],v.argmax(1),average='macro'),flush=True)
        if epoch>=3:vv.append(v);tt.append(infer(net,testset,len(te)))
    v=np.mean(vv,0);t=np.mean(tt,0)
    oof[held]=v;tests.append(t);np.savez(path,valid=v,test=t)
    del net,opt,scaler,sched;gc.collect();torch.cuda.empty_cache()
np.savez(root/'set-probs.npz',train=oof,test=np.mean(tests,0))
print('set OOF',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)

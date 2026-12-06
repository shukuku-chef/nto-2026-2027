"""Learn evidence presence and truth direction jointly, ranking factual alternatives within posts."""
from difflib import SequenceMatcher
from pathlib import Path
import gc

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

import finetune as ft
from augment import augment
from modern_verify import classes, device, infer, initialize, prepare, tok, tr, te, y

root=Path(__file__).resolve().parent
def groups(frame):
    frame=frame.reset_index(drop=True)
    rich,plain=prepare(frame)
    records=[]
    for _,g in frame.groupby('text',sort=False):
        ix=g.index.to_numpy()
        lab=pd.Categorical(g.label,categories=classes).codes
        words=[c.lower().split() for c in g.claim]
        edges=[(a,b) for a in np.flatnonzero(lab==0) for b in np.flatnonzero(lab==1)
               if SequenceMatcher(None,words[a],words[b],autojunk=False).ratio()>=.45]
        records.append(([rich[i] for i in ix],[plain[i] for i in ix],lab.tolist(),edges))
    return records
def collate(batch):
    docs=[];labs=[];pos=[];neg=[]
    for rich,plain,ys,edges in batch:
        offset=len(labs)
        docs.extend(p if rng.random()<.2 else r for r,p in zip(rich,plain))
        labs.extend(ys)
        pos.extend(offset+a for a,b in edges);neg.extend(offset+b for a,b in edges)
    return (tok.pad(docs,return_tensors='pt',pad_to_multiple_of=8).to(device),
            torch.tensor(labs,device=device),torch.tensor(pos,dtype=torch.long,device=device),
            torch.tensor(neg,dtype=torch.long,device=device))
def loss_for(logits,labels,pos,neg):
    present=labels!=2
    evidence=torch.logsumexp(logits[:,:2],1)-logits[:,2]
    direction=logits[:,0]-logits[:,1]
    smooth=lambda truth:.02+.96*truth.float()
    value=F.binary_cross_entropy_with_logits(evidence,smooth(present))
    if present.any():
        value=value+.78*F.binary_cross_entropy_with_logits(direction[present],smooth(labels[present]==0))
    if pos.numel():
        value=value+.27*F.softplus(.65-direction[pos]+direction[neg]).mean()
    return value
rich_train,plain_train=prepare(tr);rich_test,plain_test=prepare(te)
oof=np.zeros((len(tr),3));test=[]
for fold,(fit,held) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,y,tr.text)):
    cache=root/f'factorized-fold-{fold}.npz'
    if cache.exists():
        with np.load(cache) as z:oof[held]=z['valid'];test.append(z['test'])
        continue
    ft.seed(6342+fold);rng=np.random.default_rng(6342+fold)
    real=tr.iloc[fit]
    synthetic=augment(real)
    training=groups(real)+groups(synthetic)
    loader=DataLoader(training,batch_size=4,shuffle=True,collate_fn=collate)
    net=initialize().float()
    opt=torch.optim.AdamW(net.parameters(),lr=1.5e-5,weight_decay=.015)
    steps=5*len(loader)
    schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min((k+1)/max(1,.06*steps),max(.08,(steps-k)/(.94*steps))))
    scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda')
    held_p=[];test_p=[]
    for epoch in range(5):
        net.train()
        for x,lab,pos,neg in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device,enabled=device=='cuda'):
                loss=loss_for(net(**x).logits.float(),lab,pos,neg)
            scaler.scale(loss).backward();scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(),1)
            scale=scaler.get_scale();scaler.step(opt);scaler.update()
            if scaler.get_scale()>=scale:schedule.step()
        v=infer(net,[rich_train[i] for i in held])
        print('factorized fold',fold,'epoch',epoch+1,'F1',f1_score(y[held],v.argmax(1),average='macro'),flush=True)
        if epoch>=3:
            held_p.append(.8*v+.2*infer(net,[plain_train[i] for i in held]))
            test_p.append(.8*infer(net,rich_test)+.2*infer(net,plain_test))
    oof[held]=np.mean(held_p,axis=0);t=np.mean(test_p,axis=0)
    np.savez(cache,valid=oof[held],test=t);test.append(t)
    del net,opt,scaler,schedule;gc.collect();torch.cuda.empty_cache()
np.savez(root/'factorized-probs.npz',train=oof,test=np.mean(test,axis=0))
print('factorized grouped OOF',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)

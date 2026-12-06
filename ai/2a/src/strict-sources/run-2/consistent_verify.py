"""Train a shared verifier to agree between a plain claim and its factual alternatives."""
from pathlib import Path
import copy
import gc
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from augment import augment
import finetune as ft
from modern_shared import tr,te,y,tok,prepare,initialize,infer,classes,device

root=Path(__file__).resolve().parent
batch=int(os.getenv('NTO_CONSISTENT_BATCH','4'))
accumulate=max(1,12//batch)
real,plain=prepare(tr);test,test_plain=prepare(te)
def collate(rows):
    a,b,lab=zip(*rows)
    return tok.pad([*a,*b],return_tensors='pt',pad_to_multiple_of=8).to(device),torch.tensor(lab,device=device)
def posterior(net,a,b):
    return .70*infer(net,a)+.30*infer(net,b)
oof=np.zeros((len(tr),3));tests=[]
for fold,(fit,held) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,y,tr.text)):
    cache=root/f'consistent-fold-{fold}.npz'
    if cache.exists():
        saved=np.load(cache);oof[held]=saved['valid'];tests.append(saved['test']);continue
    ft.seed(3342+fold)
    syn=augment(tr.iloc[fit]).reset_index(drop=True)
    sa,sb=prepare(syn)
    rows=[(real[i],plain[i],int(y[i])) for i in fit]+list(zip(sa,sb,pd.Categorical(syn.label,categories=classes).codes.astype(int)))
    loader=DataLoader(rows,batch_size=batch,shuffle=True,collate_fn=collate)
    net=initialize()
    ema=copy.deepcopy(net).eval()
    ema.requires_grad_(False)
    groups={}
    for name,param in net.named_parameters():
        if '.layers.' in name:
            layer=int(name.split('.layers.',1)[1].split('.',1)[0]);lr=1.8e-5*(.975**(21-layer))
        elif 'embeddings' in name:lr=1.0e-5
        else:lr=2e-5
        groups.setdefault(lr,[]).append(param)
    opt=torch.optim.AdamW([{'params':v,'lr':k} for k,v in groups.items()],weight_decay=.015)
    steps=5*((len(loader)+accumulate-1)//accumulate)
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min((k+1)/max(1,.06*steps),max(.08,(steps-k)/(.94*steps))))
    scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda');updates=0;valid=[];test_predictions=[]
    for epoch in range(5):
        net.train();opt.zero_grad(set_to_none=True)
        for k,(x,labels) in enumerate(loader):
            with torch.autocast(device,enabled=device=='cuda'):
                logits=net(**x).logits.float()
                a,b=logits.chunk(2)
                ce=.65*torch.nn.functional.cross_entropy(a,labels,label_smoothing=.02)+.35*torch.nn.functional.cross_entropy(b,labels,label_smoothing=.02)
                la,lb=(a/1.4).log_softmax(-1),(b/1.4).log_softmax(-1)
                agreement=(torch.nn.functional.kl_div(la,lb.detach().exp(),reduction='batchmean')+torch.nn.functional.kl_div(lb,la.detach().exp(),reduction='batchmean'))*.5
                loss=ce+(.12 if epoch==0 else .32)*agreement
            scaler.scale(loss/accumulate).backward()
            if (k+1)%accumulate==0 or k+1==len(loader):
                scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),1)
                scale=scaler.get_scale();scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
                if scaler.get_scale()>=scale:
                    scheduler.step();updates+=1
                    if updates%5==0:
                        decay=min(.94,updates/(updates+25))
                        with torch.no_grad():
                            for avg,v in zip(ema.parameters(),net.parameters()):avg.lerp_(v,1-decay)
        v=posterior(ema,[real[i] for i in held],[plain[i] for i in held])
        print('consistent',fold,'epoch',epoch+1,'F1',f1_score(y[held],v.argmax(1),average='macro'),flush=True)
        if epoch>=3:valid.append(v);test_predictions.append(posterior(ema,test,test_plain))
        if epoch>=3:
            from capture_extra import save_development_checkpoint
            save_development_checkpoint(ema,f'consistent-fold-{fold}-epoch-{epoch+1}','/kaggle/working/extra-trained')
    oof[held]=np.mean(valid,0);t=np.mean(test_predictions,0);tests.append(t)
    np.savez(cache,valid=oof[held],test=t)
    del net,ema,opt,groups,scaler,scheduler;gc.collect();torch.cuda.empty_cache()
np.savez(root/'consistent-probs.npz',train=oof,test=np.mean(tests,0))
print('consistent grouped OOF',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)

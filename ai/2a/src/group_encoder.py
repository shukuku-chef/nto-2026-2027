"""Read a complete post with its claims, assigning one label per marked claim."""
from pathlib import Path
import os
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

root=Path(__file__).resolve().parent
train,test=[pd.read_csv(root/'data'/f'{s}.csv',dtype=str) for s in ('train','test')]
synthetic=augment(train).reset_index(drop=True)
classes=np.array(['contradicted','not_stated','supported'])
n=len(train)
ft.pack()
tok=AutoTokenizer.from_pretrained(ft.src,local_files_only=True)
dev='cuda' if torch.cuda.is_available() else 'cpu'
def groups(frame):
    records=[]
    for post,g in frame.groupby('text',sort=False):
        # Lexical sorting removes any dependence on CSV row order.
        g=g.sort_values('claim',kind='stable')
        for k in range(0,len(g),5):
            sub=g.iloc[k:k+5]
            block=tok.encode(ft.norm(ft.context(post,' '.join(sub.claim))),add_special_tokens=False)
            claims=[tok.encode(ft.norm(c),add_special_tokens=False)[:54] for c in sub.claim]
            labels=[np.flatnonzero(classes==l)[0] for l in sub.label] if 'label' in sub else [-1]*len(sub)
            records.append((block,claims,labels,sub.index.to_numpy(),sub.source.to_numpy() if 'source' in sub else sub.index.to_numpy()))
    return records
train_docs=groups(train);test_docs=groups(test);aux=groups(synthetic)
y=pd.Categorical(train.label,categories=classes).codes
class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=ft.init_model().bert
        width=self.encoder.config.hidden_size
        self.head=nn.Sequential(nn.Dropout(.1),nn.Linear(2*width,width),nn.GELU(),nn.LayerNorm(width),nn.Dropout(.1),nn.Linear(width,3))
    def forward(self,b):
        ids,mask,segments,markers,owners,_,_=b
        h=self.encoder(input_ids=ids,attention_mask=mask,token_type_ids=segments).last_hidden_state
        local=h[owners,markers]
        return self.head(torch.cat([local,h[owners,0]],dim=1))
def collate(batch,training=False,rotation=0):
    ids=[];segs=[];markers=[];owners=[];ys=[];indices=[]
    for row,(post,claims,labels,original,_) in enumerate(batch):
        order=np.random.permutation(len(claims)) if training else np.roll(np.arange(len(claims)),rotation)
        budget=448-sum(len(c)+2 for c in claims)-2
        context=post[:budget] if len(post)<=budget else post[:budget*2//3]+post[-(budget-budget*2//3):]
        tokens=[tok.cls_token_id,*context,tok.sep_token_id];segs.append([0]*len(tokens))
        for j in order:
            markers.append(len(tokens));owners.append(row);ys.append(labels[j]);indices.append(original[j])
            segment=[tok.cls_token_id,*claims[j],tok.sep_token_id]
            tokens.extend(segment);segs[-1].extend([1]*len(segment))
        ids.append(tokens)
    length=((max(map(len,ids))+7)//8)*8
    mask=[[1]*len(a)+[0]*(length-len(a)) for a in ids]
    ids=[a+[tok.pad_token_id]*(length-len(a)) for a in ids]
    segs=[a+[0]*(length-len(a)) for a in segs]
    return [torch.as_tensor(x,device=dev) for x in [ids,mask,segs,markers,owners,ys]]+[indices]
def predict(model,docs,size):
    model.eval();total=np.zeros((size,3));counts=np.zeros(size)
    with torch.inference_mode():
        for shift in (0,1):
            for b in DataLoader(docs,batch_size=12,collate_fn=lambda v:collate(v,rotation=shift)):
                with torch.autocast(dev,enabled=dev=='cuda'):out=model(b)
                total[b[-1]]+=out.float().softmax(-1).cpu().numpy();counts[b[-1]]+=1
    return total/counts.clip(1)[:,None]
folds=StratifiedGroupKFold(3,shuffle=True,random_state=42)
oof=np.zeros((n,3));tests=[]
for fold,(fit,held) in enumerate(folds.split(train,y,train.text)):
    ft.seed(42+fold)
    p=root/f'group-fold-{fold}.npz'
    if p.exists():
        blob=np.load(p);oof[held]=blob['valid'];tests.append(blob['test']);continue
    fit=set(fit);check=set(held)
    docs=[row for row in train_docs+aux if all(i in fit for i in row[-1])]
    valid=[row for row in train_docs if row[-1][0] in check]
    model=Reader().to(dev)
    opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':1.8e-5},{'params':model.head.parameters(),'lr':6e-5}],weight_decay=.01)
    loader=DataLoader(docs,batch_size=8,shuffle=True,collate_fn=lambda b:collate(b,training=True))
    steps=len(loader)*7
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:min((i+1)/max(1,steps*.06),max(.10,(steps-i)/(.94*steps))))
    scaler=torch.amp.GradScaler('cuda',enabled=dev=='cuda')
    val_preds=[];test_preds=[]
    for epoch in range(7):
        model.train()
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev,enabled=dev=='cuda'):
                logits=model(batch)
                loss=nn.functional.cross_entropy(logits,batch[-2],label_smoothing=.025)
            scaler.scale(loss).backward();scaler.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),1.)
            scaler.step(opt);scaler.update();sched.step()
        if epoch>=4:
            val_preds.append(predict(model,valid,n)[held]);test_preds.append(predict(model,test_docs,len(test)))
            print('group',fold,epoch+1,'F1',f1_score(y[held],val_preds[-1].argmax(1),average='macro'),flush=True)
    v=np.mean(val_preds,axis=0);t=np.mean(test_preds,axis=0)
    np.savez(p,valid=v,test=t);oof[held]=v;tests.append(t)
    del model,opt,scaler,sched;torch.cuda.empty_cache()
np.savez(root/'group-probs.npz',train=oof,test=np.mean(tests,axis=0))
print('group OOF',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)

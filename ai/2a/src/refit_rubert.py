"""Measure the training-size effect on a held fold and refit the counterfactual RuBERT on all official labels."""
import argparse
import gc
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.model_selection import GroupShuffleSplit,StratifiedGroupKFold
from sklearn.metrics import f1_score
from augment import augment
import finetune as ft
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['pilot','standard','full']);parser.add_argument('--seed',type=int,default=42);args=parser.parse_args()
tr,te=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test')]
cls=['supported','contradicted','not_stated'];y=pd.Categorical(tr.label,categories=cls).codes.astype(int)
folds=list(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,y,tr.text))
oof=np.zeros((4,len(tr),3))
for k,(_,held) in enumerate(folds):
    z=np.load(root/f'bert-cf-fold-{k}.npz');oof[:,held]=z['valid']
configs=[(0,1),(1,2),(2,3),(3,4),(1,4),(2,4)]
start,end=max(configs,key=lambda w:f1_score(y,oof[w[0]:w[1]].mean(0).argmax(1),average='macro'))
if args.mode=='pilot':
    train_ids,held=folds[0]
    subset,_=next(GroupShuffleSplit(1,train_size=2/3,random_state=42).split(train_ids,groups=tr.text.iloc[train_ids]))
    fit=train_ids[subset]
elif args.mode=='standard':fit,held=folds[0]
else:fit=np.arange(len(tr));held=np.array([],dtype=int)
ft.seed(args.seed);tokenizer=AutoTokenizer.from_pretrained(ft.src,local_files_only=True)
frame=pd.concat([tr,te],ignore_index=True)
a,b=ft.prepare(frame)
syn=augment(tr.iloc[fit]).reset_index(drop=True);sa,sb=ft.prepare(syn)
tokens=tokenizer(a+sa,b+sb,max_length=224,truncation='longest_first')
labels=np.r_[y,np.full(len(te),-1),pd.Categorical(syn.label,categories=cls).codes].astype(int)
dev='cuda' if torch.cuda.is_available() else 'cpu'
def collate(ix):
    x=tokenizer.pad([{k:v[i] for k,v in tokens.items()} for i in ix],return_tensors='pt',pad_to_multiple_of=8)
    return x.to(dev),torch.tensor(labels[ix],device=dev)
def predict(net,ids):
    net.eval();out=[]
    with torch.inference_mode():
        for x,_ in DataLoader(ids,batch_size=28,collate_fn=collate):
            with torch.autocast(dev,enabled=dev=='cuda'):z=net(**x).logits
            out.append(z.float().softmax(1).cpu().numpy())
    return np.vstack(out)
model=ft.init_model().to(dev);opt=torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
loader=DataLoader(np.r_[fit,np.arange(len(syn))+len(frame)],batch_size=16,shuffle=True,collate_fn=collate)
steps=4*len(loader);sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:min((i+1)/max(1,steps*.06),max(.12,(steps-i)/(.94*steps))))
scaler=torch.amp.GradScaler('cuda',enabled=dev=='cuda');valid=[];tests=[]
for e in range(4):
    model.train()
    for x,target in loader:
        opt.zero_grad(set_to_none=True)
        with torch.autocast(dev,enabled=dev=='cuda'):loss=torch.nn.functional.cross_entropy(model(**x).logits,target)
        scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1)
        sc=scaler.get_scale();scaler.step(opt);scaler.update()
        if scaler.get_scale()>=sc:sch.step()
    if start<=e<end:
        if args.mode!='full':valid.append(predict(model,held))
        else:tests.append(predict(model,np.arange(len(tr),len(frame))))
    print(args.mode,'RuBERT epoch',e+1,'fit posts',tr.text.iloc[fit].nunique(),flush=True)
if args.mode!='full':
    v=np.mean(valid,0);full=oof[start:end,held].mean(0)
    print('held macro-F1 small/standard',100*f1_score(y[held],v.argmax(1),average='macro'),100*f1_score(y[held],full.argmax(1),average='macro'),flush=True)
    np.savez(root/f'bert-cf-{args.mode}-{args.seed}.npz',held=held,valid=v)
else:np.save(root/f'bert-cf-full-{args.seed}-test.npy',np.mean(tests,0))

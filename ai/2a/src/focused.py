"""Contrast the edited details in neighbouring claims and train with fold-local rewrites."""
from difflib import SequenceMatcher
from pathlib import Path
import gc
import re
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
import finetune as ft
from transfer_edits import spans,synthetic_pairs
from augment import augment

root=Path(__file__).resolve().parent
tr,te=[pd.read_csv(root/'data'/f'{s}.csv',dtype=str) for s in ('train','test')]
n=len(tr);total=n+len(te)
classes=np.array(['supported','contradicted','not_stated'])
y=pd.Categorical(tr.label,categories=classes).codes.astype(int)
tok=AutoTokenizer.from_pretrained(ft.src,local_files_only=True)
dev='cuda' if torch.cuda.is_available() else 'cpu'

def inputs(df):
    out={}
    for post,g in df.groupby('text',sort=False):
        variants={i:spans(s) for i,s in g.claim.items()}
        tokens={i:[p[0] for p in parts] for i,parts in variants.items()}
        for i,c in g.claim.items():
            best=max((j for j in variants if j!=i),key=lambda j:SequenceMatcher(None,tokens[i],tokens[j],autojunk=False).ratio(),default=None)
            highlighted=c;alternate=''
            if best is not None:
                match=SequenceMatcher(None,tokens[i],tokens[best],autojunk=False)
                if match.ratio()>=.48:
                    changes=[(l,r,k,m) for t,l,r,k,m in match.get_opcodes() if t!='equal']
                    alt=[]
                    for l,r,k,m in changes[::-1]:
                        if r>l:
                            start,stop=variants[i][l][1],variants[i][r-1][2]
                            highlighted=highlighted[:start]+' «'+c[start:stop]+'» '+highlighted[stop:]
                        if m>k:alt.insert(0,' '.join(tokens[best][k:m]))
                    alternate=' / '.join(alt)
            second=highlighted+(' [SEP] В другом варианте: '+alternate if alternate else '')
            out[i]=(ft.norm(ft.context(post,c+' '+alternate)),ft.norm(second))
    order=[out[i] for i in df.index]
    return tok([a for a,b in order],[b for a,b in order],max_length=224,truncation=True)
original=pd.concat([tr,te],ignore_index=True)
static=inputs(original)
def flatten(d):
    return [{k:v[i] for k,v in d.items()} for i in range(len(d['input_ids']))]
base_inputs=flatten(static)
def collate(batch):
    return tok.pad([item[0] for item in batch],return_tensors='pt',pad_to_multiple_of=8).to(dev),[item[1] for item in batch]
def evaluate(model,ix):
    model.eval();values=[]
    with torch.inference_mode():
        for b,pos in DataLoader([(base_inputs[i],i) for i in ix],batch_size=24,collate_fn=collate):
            with torch.autocast(dev,enabled=dev=='cuda'):logits=model(**b).logits
            values.append(logits.float().softmax(1).cpu().numpy())
    return np.vstack(values)
folds=StratifiedGroupKFold(3,shuffle=True,random_state=42)
oof=np.zeros((n,3));tests=[]
for fold,(fit,held) in enumerate(folds.split(tr,y,tr.text)):
    ft.seed(302+fold);rng=np.random.default_rng(302+fold)
    cache=root/f'focused-fold-{fold}.npz'
    if cache.exists():
        data=np.load(cache);oof[held]=data['valid'];tests.append(data['test']);continue
    train=tr.iloc[fit]
    syn=pd.concat([synthetic_pairs(train),augment(train)]).drop_duplicates(['text','claim']).reset_index(drop=True)
    # Teach the meaning of a minimal edit using its real, supported sibling as context.
    augmented=pd.concat([syn,train[['text','claim','label']]],ignore_index=True).drop_duplicates(['text','claim']).reset_index(drop=True)
    sx=flatten(inputs(augmented));sy=pd.Categorical(augmented.label,categories=classes).codes.astype(int)
    realrows=[(base_inputs[i],int(y[i])) for i in fit]
    auxrows=[(sx[i],int(sy[i])) for i in range(len(syn))]
    model=ft.init_model().to(dev)
    opt=torch.optim.AdamW(model.parameters(),lr=1.7e-5,weight_decay=.01)
    decay=[.85,.65,.40,.20,.05]
    steps=sum((len(fit)+min(len(auxrows),int(level*len(fit)))+15)//16 for level in decay)
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:min((i+1)/max(1,.06*steps),max(.10,(steps-i)/(.94*steps))))
    scaler=torch.amp.GradScaler('cuda',enabled=dev=='cuda')
    vv=[];tt=[]
    for epoch,ratio in enumerate(decay):
        selected=rng.choice(len(auxrows),min(len(auxrows),int(ratio*len(fit))),replace=False)
        mixed=realrows+[auxrows[i] for i in selected]
        model.train()
        for batch,labels in DataLoader(mixed,batch_size=16,shuffle=True,collate_fn=collate):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev,enabled=dev=='cuda'):
                loss=torch.nn.functional.cross_entropy(model(**batch).logits,torch.tensor(labels,device=dev),label_smoothing=.02)
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1)
            scale=scaler.get_scale();scaler.step(opt);scaler.update()
            if scaler.get_scale()>=scale:sch.step()
        v=evaluate(model,held)
        print('focused fold',fold,'epoch',epoch+1,'F1',f1_score(y[held],v.argmax(1),average='macro'),flush=True)
        if epoch>=3:
            vv.append(v);tt.append(evaluate(model,np.arange(n,total)))
    v=np.mean(vv,axis=0);t=np.mean(tt,axis=0);np.savez(cache,valid=v,test=t)
    oof[held]=v;tests.append(t)
    del model,opt,scaler,sch;gc.collect();torch.cuda.empty_cache()
np.savez(root/'focused-probs.npz',train=oof,test=np.mean(tests,axis=0))
print('focused OOF',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)

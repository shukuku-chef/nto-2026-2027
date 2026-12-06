"""Verify source/claim pairs without sibling cues and learn to abstain on topical distractor posts."""
from pathlib import Path
import gc,re
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from augment import augment
import finetune as ft
root=Path(__file__).resolve().parent
train,test=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test')]
cls=['supported','contradicted','not_stated'];y=pd.Categorical(train.label,categories=cls).codes.astype(int)
tok=AutoTokenizer.from_pretrained(ft.src,local_files_only=True)
device='cuda' if torch.cuda.is_available() else 'cpu'
def encode(data):
    # Preserve distinct anonymous entities consistently within each premise/hypothesis pair.
    pairs=[]
    for post,claim in data:
        mapping={}
        def alias(m):
            term=m.group()
            if term not in mapping:mapping[term]='объект '+str(len(mapping)+1)
            return mapping[term]
        text=re.sub('⟦[^⟧]+⟧',alias,ft.context(post,claim))
        claim=re.sub('⟦[^⟧]+⟧',alias,claim)
        pairs.append((text,claim))
    enc=tok([a for a,b in pairs],[b for a,b in pairs],truncation=True,max_length=264)
    return [{k:v[j] for k,v in enc.items()} for j in range(len(data))]
def negatives(frame):
    docs=frame.text.unique().tolist()
    vec=TfidfVectorizer(analyzer='char',ngram_range=(3,4),min_df=2,max_features=36000,sublinear_tf=True)
    sources=vec.fit_transform(docs)
    positives=frame[frame.label=='supported']
    q=vec.transform(positives.claim);out=[]
    anchors=lambda s:set(re.findall(r'⟦[^⟧]+⟧|\b[А-ЯЁ][а-яё]{3,}\b|\b\d{2,}\b',s))
    facts=[anchors(d) for d in docs];topics=[ft.stem(d) for d in docs]
    for row,(_,item) in enumerate(positives.iterrows()):
        anchor=anchors(item.claim);stem=ft.stem(item.claim)
        if not anchor or not stem:continue
        score=(q[row]@sources.T).toarray().ravel()
        order=np.argsort(-score,kind='stable')[:32]
        for j in order:
            if docs[j]==item.text or score[j]>.42 or score[j]<.07 or anchor&facts[j]:continue
            if len(stem&topics[j])/len(stem)>.48:continue
            out.append((docs[j],item.claim));break
    return out
def collate(rows):
    s,y=zip(*rows)
    return tok.pad(s,return_tensors='pt',pad_to_multiple_of=8).to(device),torch.tensor(y,device=device)
def infer(net,rows):
    net.eval();out=[]
    with torch.inference_mode():
        for x,_ in DataLoader([(s,0) for s in rows],batch_size=24,collate_fn=collate):
            with torch.autocast(device,enabled=device=='cuda'):z=net(**x).logits
            out.append(z.float().softmax(1).cpu().numpy())
    return np.vstack(out)
real=encode(list(zip(train.text,train.claim)));test_rows=encode(list(zip(test.text,test.claim)))
oof=np.zeros((len(train),3));tests=[]
for fold,(fit,held) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(train,y,train.text)):
    ft.seed(2042+fold);path=root/f'absolute-fold-{fold}.npz'
    if path.exists():
        z=np.load(path);oof[held]=z['valid'];tests.append(z['test']);continue
    frame=train.iloc[fit];syn=augment(frame);neut=negatives(frame)
    aux=encode(list(zip(syn.text,syn.claim))+neut)
    lab=np.r_[pd.Categorical(syn.label,categories=cls).codes,np.full(len(neut),2)].astype(int)
    rng=np.random.default_rng(2042+fold);net=ft.init_model().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=1.45e-5,weight_decay=.01)
    levels=[.7,.55,.35,.15,.05]
    steps=sum((len(fit)+min(len(aux),int(w*len(fit)))+15)//16 for w in levels)
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min((k+1)/max(1,.06*steps),max(.10,(steps-k)/(.94*steps))))
    scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda');vv=[];tt=[]
    for epoch,w in enumerate(levels):
        idx=rng.choice(len(aux),min(len(aux),int(w*len(fit))),replace=False)
        rows=[(real[i],int(y[i])) for i in fit]+[(aux[i],int(lab[i])) for i in idx]
        net.train()
        for x,t in DataLoader(rows,batch_size=16,shuffle=True,collate_fn=collate):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device,enabled=device=='cuda'):loss=torch.nn.functional.cross_entropy(net(**x).logits,t,label_smoothing=.025)
            scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),1)
            scale=scaler.get_scale();scaler.step(opt);scaler.update()
            if scaler.get_scale()>=scale:sch.step()
        v=infer(net,[real[i] for i in held]);print('absolute',fold,'epoch',epoch+1,'F1',f1_score(y[held],v.argmax(1),average='macro'),flush=True)
        if epoch>=3:vv.append(v);tt.append(infer(net,test_rows))
    v=np.mean(vv,0);t=np.mean(tt,0);oof[held]=v;tests.append(t);np.savez(path,valid=v,test=t)
    del net,opt,sch,scaler;gc.collect();torch.cuda.empty_cache()
np.savez(root/'absolute-probs.npz',train=oof,test=np.mean(tests,0))
print('absolute OOF',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)

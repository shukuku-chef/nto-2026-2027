"""Train the open-book Russian T5 reader to return a three-way answer to factual questions."""
import gc
import os
from pathlib import Path
from difflib import SequenceMatcher
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from reader_score import initialize,normalize
from augment import augment
import finetune as ft

root=Path(__file__).resolve().parent
tr,te=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test')]
classes=['supported','contradicted','not_stated']
y=pd.Categorical(tr.label,categories=classes).codes.astype(int)
tok=AutoTokenizer.from_pretrained(root/'reader-weights',local_files_only=True)
device='cuda' if torch.cuda.is_available() else 'cpu'
use_amp=device=='cuda' and os.getenv('NTO_READER_FLOAT32','1')=='0'
def encode(frame):
    texts={}
    for post,g in frame.groupby('text',sort=False):
        tokens={i:c.lower().split() for i,c in g.claim.items()}
        for i,c in g.claim.items():
            a=tokens[i];b=max((v for j,v in tokens.items() if j!=i),key=lambda v:SequenceMatcher(None,a,v,autojunk=False).ratio(),default=[])
            seq=SequenceMatcher(None,a,b,autojunk=False);mine=[];alternative=[]
            if seq.ratio()>.48:
                for op,l,h,k,z in seq.get_opcodes():
                    if op!='equal':mine+=a[l:h];alternative+=b[k:z]
            clue=' Уточнение: '+' '.join(mine)+' или '+' '.join(alternative)+'?' if mine or alternative else ''
            source=normalize(ft.context(post,c+' '+' '.join(alternative)))
            # Preserve the question downstream of source truncation.
            question=' Вопрос: верно ли по тексту, что '+normalize(c)+'?'+normalize(clue)+' Ответ: да, нет или неизвестно.'
            prefix=tok.encode('comprehend | '+source,add_special_tokens=False)
            suffix=tok.encode(question,add_special_tokens=True)[:140]
            limit=272-len(suffix)
            if len(prefix)>limit:prefix=prefix[:limit*3//4]+prefix[-(limit-limit*3//4):]
            texts[i]=prefix+suffix
    return [texts[i] for i in frame.index]
class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        net=initialize()
        self.encoder=net.encoder;self.decoder=net.decoder
        self.classifier=nn.Linear(net.config.d_model,3)
        ids=[tok.encode(w,add_special_tokens=False)[0] for w in ['да','нет','неизвестно']]
        with torch.no_grad():
            if len(set(ids))==3:self.classifier.weight.copy_(net.lm_head.weight[ids].float().cpu())
            self.classifier.bias.zero_()
        self.scale=net.config.d_model**-.5 if net.config.tie_word_embeddings else 1.
    def forward(self,x):
        h=self.encoder(**x).last_hidden_state
        start=torch.zeros((len(h),1),dtype=torch.long,device=h.device)
        z=self.decoder(input_ids=start,encoder_hidden_states=h,encoder_attention_mask=x.attention_mask,use_cache=False).last_hidden_state[:,0]
        return self.classifier(z.float()*self.scale)
def collate(rows):
    seq,labels=zip(*rows)
    return tok.pad({'input_ids':list(seq)},return_tensors='pt',pad_to_multiple_of=8).to(device),torch.tensor(labels,device=device)
def predict(net,rows):
    net.eval();out=[]
    with torch.inference_mode():
        for x,_ in DataLoader([(r,0) for r in rows],batch_size=int(os.getenv('NTO_READER_INFER_BATCH','16')),collate_fn=collate):
            with torch.autocast(device,enabled=use_amp):z=net(x)
            if not torch.isfinite(z).all():z=net(x)
            p=z.float().softmax(1)
            if not torch.isfinite(p).all():raise ArithmeticError('Nonfinite T5 output')
            out.append(p.cpu().numpy())
    return np.concatenate(out)
original=encode(tr);test=encode(te);oof=np.zeros((len(tr),3));tests=[]
for fold,(fit,held) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,y,tr.text)):
    ft.seed(1742+fold);cache=root/f'reader-fold-{fold}.npz'
    if cache.exists():
        z=np.load(cache);oof[held]=z['valid'];tests.append(z['test']);continue
    syn=augment(tr.iloc[fit]).reset_index(drop=True)
    rows=[(original[i],int(y[i])) for i in fit]+list(zip(encode(syn),pd.Categorical(syn.label,categories=classes).codes.astype(int)))
    batch=int(os.getenv('NTO_READER_BATCH','8'))
    if batch<=0 or 16%batch:raise ValueError('Microbatch must divide sixteen')
    accumulate=16//batch
    loader=DataLoader(rows,batch_size=batch,collate_fn=collate,shuffle=True)
    net=Reader().float().to(device)
    if os.getenv('NTO_READER_UPPER')=='1':
        for stack in [net.encoder,net.decoder]:
            stack.embed_tokens.requires_grad_(False)
            for layer in stack.block[:6]:layer.requires_grad_(False)
    opt=torch.optim.AdamW([{'params':[p for p in net.encoder.parameters() if p.requires_grad],'lr':1.8e-5},
                            {'params':[p for name,p in net.decoder.named_parameters() if p.requires_grad and not name.startswith('embed_tokens.')],'lr':2e-5},
                            {'params':net.classifier.parameters(),'lr':8e-5}],weight_decay=.008)
    steps=4*((len(loader)+accumulate-1)//accumulate)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min((k+1)/max(1,.05*steps),max(.12,(steps-k)/(.95*steps))))
    scaler=torch.amp.GradScaler('cuda',enabled=use_amp);vv=[];tt=[]
    for epoch in range(4):
        net.train();opt.zero_grad(set_to_none=True)
        for k,(x,label) in enumerate(loader):
            with torch.autocast(device,enabled=use_amp):
                logits=net(x)
            if not torch.isfinite(logits).all():logits=net(x)
            if not torch.isfinite(logits).all():raise ArithmeticError('Nonfinite FP32 training logits')
            loss=nn.functional.cross_entropy(logits.float(),label,label_smoothing=.015)
            scaler.scale(loss*len(label)/min(16,len(rows)-(k*batch//16)*16)).backward()
            if (k+1)%accumulate==0 or k+1==len(loader):
                scaler.unscale_(opt);nn.utils.clip_grad_norm_(net.parameters(),1)
                scale=scaler.get_scale();scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
                if scaler.get_scale()>=scale:sched.step()
        v=predict(net,[original[i] for i in held]);print('reader',fold,'epoch',epoch+1,'F1',f1_score(y[held],v.argmax(1),average='macro'),flush=True)
        if epoch>=2:vv.append(v);tt.append(predict(net,test))
    v=np.mean(vv,0);t=np.mean(tt,0);oof[held]=v;tests.append(t);np.savez(cache,valid=v,test=t)
    if fold==0 and os.getenv('NTO_READER_PILOT_STOP')=='1' and f1_score(y[held],v.argmax(1),average='macro')<.78:
        print('Reader screening fold below 0.78',flush=True)
        raise SystemExit(0)
    del net,opt,sched,scaler;gc.collect();torch.cuda.empty_cache()
np.savez(root/'reader-probs.npz',train=oof,test=np.mean(tests,0))
print('reader grouped OOF',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)

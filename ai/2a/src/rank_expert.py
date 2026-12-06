"""Train an antisymmetric direction expert, emphasizing pairs that share the same lexical evidence."""
from pathlib import Path
from difflib import SequenceMatcher
import gc,os
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoTokenizer
from augment import augment
from transfer_edits import spans
import finetune as ft

root=Path(__file__).resolve().parent
tr,te=[pd.read_csv(root/'data'/f'{s}.csv') for s in ('train','test')]
df=pd.concat([tr,te],ignore_index=True);n=len(tr)
classes=['supported','contradicted','not_stated'];y=pd.Categorical(tr.label,categories=classes).codes.astype(int)
tok=AutoTokenizer.from_pretrained(ft.src,local_files_only=True)
device='cuda' if torch.cuda.is_available() else 'cpu'
batch_size=int(os.getenv('NTO_RANK_BATCH','6'));acc=max(1,round(8/batch_size))
def pairs(frame):
    rows=[];edges=[];hard=[]
    for post,g in frame.groupby('text',sort=False):
        ids=g.index.to_list()
        terms={i:[v[0] for v in spans(c)] for i,c in g.claim.items()}
        for t,i in enumerate(ids):
            a=terms[i]
            for j in ids[:t]:
                b=terms[j];m=SequenceMatcher(None,a,b,autojunk=False)
                if m.ratio()<.4:continue
                left=[];right=[]
                for op,l,h,k,z in m.get_opcodes():
                    if op!='equal':left+=a[l:h];right+=b[k:z]
                seen=ft.stem(post)
                def present(terms):
                    stems=ft.stem(' '.join(terms))
                    return bool(stems) and stems.issubset(seen)
                hard.append(present(left)==present(right))
                views=[]
                for claim,own,other in [(g.claim[i],left,right),(g.claim[j],right,left)]:
                    clue=' [SEP] '+' '.join(own)+' [SEP] '+' '.join(other)
                    p=ft.norm(ft.context(post,claim+' '+' '.join(other)))
                    views.append(dict(tok(p,ft.norm(claim+clue),truncation=True,max_length=232)))
                rows.append(views);edges.append((i,j))
    return rows,np.array(edges),np.array(hard)
def collate(batch):
    inp,labels=zip(*batch)
    z=[row[0] for row in inp]+[row[1] for row in inp]
    return tok.pad(z,return_tensors='pt',pad_to_multiple_of=8).to(device),torch.tensor(labels,device=device)
class Ranker(nn.Module):
    def __init__(self):
        super().__init__();self.nli=ft.init_model()
        self.head=nn.Sequential(nn.Linear(768*2,128),nn.Tanh(),nn.Dropout(.1),nn.Linear(128,1))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,x):
        h=self.nli.bert(**x).pooler_output
        a,b=h.chunk(2);la,lb=self.nli.classifier(self.nli.dropout(h)).chunk(2)
        learned=(self.head(torch.cat((a,b),1))-self.head(torch.cat((b,a),1))).squeeze(1)
        return .5*((la[:,0]-la[:,1])-(lb[:,0]-lb[:,1]))+learned,la,lb
def predict(net,items):
    out=[];net.eval()
    with torch.inference_mode():
        for x,_ in DataLoader([(b,0) for b in items],collate_fn=collate,batch_size=batch_size*2):
            with torch.autocast(device,enabled=device=='cuda'):val=net(x)[0]
            out.append(val.float().cpu().numpy())
    return np.concatenate(out)
base,edges,hard=pairs(df)
real_target=np.full(len(edges),-1)
for k,(i,j) in enumerate(edges):
    if i<n and {y[i],y[j]}=={0,1}:real_target[k]=int(y[i]==0)
out=np.zeros(len(edges));test_idx=np.flatnonzero(edges[:,0]>=n);tests=[]
for fold,(fit,held) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,y,tr.text)):
    ft.seed(1842+fold);cache=root/f'rank-fold-{fold}.npz';vid=np.flatnonzero(np.isin(edges[:,0],held))
    if cache.exists():
        z=np.load(cache);out[vid]=z['valid'];tests.append(z['test']);continue
    select=np.flatnonzero(np.isin(edges[:,0],fit)&(real_target>=0))
    real=[(base[i],int(real_target[i])) for i in select]
    extra=[(base[i],int(real_target[i])) for i in select if hard[i]]
    syn=augment(tr.iloc[fit]).reset_index(drop=True)
    sx,se,_=pairs(syn)
    synthetic=[(sx[k],int(syn.label.iloc[i]=='supported')) for k,(i,j) in enumerate(se) if {syn.label.iloc[i],syn.label.iloc[j]}=={'supported','contradicted'}]
    rows=real+extra+synthetic
    loader=DataLoader(rows,batch_size=batch_size,collate_fn=collate,shuffle=True)
    net=Ranker().to(device)
    opt=torch.optim.AdamW([{'params':net.nli.parameters(),'lr':1.4e-5},{'params':net.head.parameters(),'lr':8e-5}],weight_decay=.01)
    steps=5*((len(loader)+acc-1)//acc);sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min((k+1)/max(1,steps*.08),max(.1,(steps-k)/(.92*steps))))
    scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda');vv=[];tt=[]
    for epoch in range(5):
        net.train();opt.zero_grad(set_to_none=True)
        for k,(x,target) in enumerate(loader):
            with torch.autocast(device,enabled=device=='cuda'):
                rank,la,lb=net(x)
                loss=nn.functional.binary_cross_entropy_with_logits(rank,target.float()*.97+.015)+.18*(nn.functional.cross_entropy(la,1-target)+nn.functional.cross_entropy(lb,target))
            scaler.scale(loss/acc).backward()
            if (k+1)%acc==0 or k+1==len(loader):
                scaler.unscale_(opt);nn.utils.clip_grad_norm_(net.parameters(),1)
                scale=scaler.get_scale();scaler.step(opt);scaler.update();opt.zero_grad(set_to_none=True)
                if scaler.get_scale()>=scale:sched.step()
        v=predict(net,[base[i] for i in vid]);gold=real_target[vid];mask=gold>=0
        print('rank',fold,'epoch',epoch+1,'direction',np.mean((v[mask]>0)==gold[mask]),'hard',np.mean((v[mask&hard[vid]]>0)==gold[mask&hard[vid]]),flush=True)
        if epoch>=3:vv.append(v);tt.append(predict(net,[base[i] for i in test_idx]))
    v=np.mean(vv,0);t=np.mean(tt,0);out[vid]=v;tests.append(t);np.savez(cache,valid=v,test=t)
    del net,opt,sched,scaler;gc.collect();torch.cuda.empty_cache()
out[test_idx]=np.mean(tests,0)
np.savez(root/'rank-scores.npz',edges=edges,logits=out)
print('rank finished',len(edges),flush=True)

"""Adapt a compact retrieval encoder to compare claims and supporting passages directly."""
from difflib import SequenceMatcher
from pathlib import Path
import gc,os
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from e5_evidence import initialize
from augment import augment
from transfer_edits import spans,synthetic_pairs
import finetune as ft
root=Path(__file__).resolve().parent
tr,te=[pd.read_csv(root/'data'/f'{x}.csv') for x in ('train','test')]
classes=['supported','contradicted','not_stated']
y=pd.Categorical(tr.label,categories=classes).codes.astype(int)
tok=AutoTokenizer.from_pretrained(root/'e5-weights',local_files_only=True)
device='cuda' if torch.cuda.is_available() else 'cpu'
batch_size=int(os.getenv('NTO_E5_BATCH','16'))
def encode(frame):
    rows={}
    for post,g in frame.groupby('text',sort=False):
        parts={i:spans(c) for i,c in g.claim.items()};terms={i:[w[0] for w in v] for i,v in parts.items()}
        for i,c in g.claim.items():
            a=terms[i];b=max((v for j,v in terms.items() if j!=i),key=lambda v:SequenceMatcher(None,a,v,autojunk=False).ratio(),default=[])
            m=SequenceMatcher(None,a,b,autojunk=False);changed=[];other=[]
            if m.ratio()>.45:
                for op,l,h,k,z in m.get_opcodes():
                    if op!='equal':
                        if h>l:changed.append((parts[i][l][1],parts[i][h-1][2]))
                        other+=b[k:z]
            query='query: '+c
            passage='passage: '+ft.context(post,c+' '+' '.join(other))
            if other:query+=' Альтернатива: '+' '.join(other)+'.'
            # Offsets refer to the unnormalized query to keep anonymized markers aligned.
            pack=tok(query,ft.norm(passage),truncation=True,max_length=244,return_offsets_mapping=True)
            offsets=pack.pop('offset_mapping');which=pack.sequence_ids()
            q=[s==0 for s in which];p=[s==1 for s in which]
            mark=[s==0 and any(l<right+7 and h>left+7 for left,right in changed) for (l,h),s in zip(offsets,which)]
            rows[i]=(dict(pack),q,p,mark)
    return [rows[i] for i in frame.index]
class Verify(nn.Module):
    def __init__(self):
        super().__init__();self.net=initialize().float()
        self.net.embeddings.word_embeddings.weight.requires_grad_(False)
        self.head=nn.Sequential(nn.Linear(384*5,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.15),nn.Linear(256,3))
    def forward(self,x,q,p,m):
        h=self.net(**x).last_hidden_state
        def avg(mask):return (h*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        a,b,c=avg(q),avg(p),avg(m)
        return self.head(torch.cat([h[:,0],a,b,a*b,c],1))
def collate(batch):
    rows,labels=zip(*batch)
    x=tok.pad([v[0] for v in rows],return_tensors='pt',pad_to_multiple_of=8).to(device)
    size=x.input_ids.shape[1]
    masks=[torch.tensor([v[k]+[False]*(size-len(v[k])) for v in rows],device=device) for k in [1,2,3]]
    return x,*masks,torch.tensor(labels,device=device)
def infer(net,rows):
    outs=[];net.eval()
    with torch.inference_mode():
        for x,q,p,m,_ in DataLoader([(r,0) for r in rows],batch_size=batch_size*2,collate_fn=collate):
            with torch.autocast(device,enabled=device=='cuda'):z=net(x,q,p,m)
            outs.append(z.float().softmax(1).cpu().numpy())
    return np.vstack(outs)
real=encode(tr);testrows=encode(te)
oof=np.zeros((len(tr),3));tests=[]
for fold,(fit,held) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(tr,y,tr.text)):
    ft.seed(1942+fold);path=root/f'e5-fold-{fold}.npz'
    if path.exists():
        z=np.load(path);oof[held]=z['valid'];tests.append(z['test']);continue
    rng=np.random.default_rng(1942+fold)
    training=tr.iloc[fit];syn=pd.concat([augment(training),synthetic_pairs(training)]).drop_duplicates(['text','claim']).reset_index(drop=True)
    sx=encode(syn);sy=pd.Categorical(syn.label,categories=classes).codes.astype(int)
    net=Verify().to(device)
    opt=torch.optim.AdamW([{'params':[p for p in net.net.parameters() if p.requires_grad],'lr':3e-5},{'params':net.head.parameters(),'lr':1.1e-4}],weight_decay=.01)
    levels=[.6,.45,.25,.1,0.]
    steps=sum((len(fit)+min(len(syn),int(len(fit)*v))+batch_size-1)//batch_size for v in levels)
    sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min((k+1)/max(1,steps*.065),max(.12,(steps-k)/(.935*steps))))
    scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda');vv=[];tt=[]
    for epoch,w in enumerate(levels):
        extra=rng.choice(len(syn),min(len(syn),int(len(fit)*w)),replace=False)
        data=[(real[i],int(y[i])) for i in fit]+[(sx[i],int(sy[i])) for i in extra]
        net.train()
        for x,q,p,m,lab in DataLoader(data,batch_size=batch_size,shuffle=True,collate_fn=collate):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device,enabled=device=='cuda'):loss=nn.functional.cross_entropy(net(x,q,p,m),lab,label_smoothing=.02)
            scaler.scale(loss).backward();scaler.unscale_(opt);nn.utils.clip_grad_norm_(net.parameters(),1)
            scale=scaler.get_scale();scaler.step(opt);scaler.update()
            if scaler.get_scale()>=scale:sch.step()
        v=infer(net,[real[i] for i in held])
        print('E5 fold',fold,'epoch',epoch+1,'F1',f1_score(y[held],v.argmax(1),average='macro'),flush=True)
        if epoch>=3:vv.append(v);tt.append(infer(net,testrows))
    v=np.mean(vv,0);t=np.mean(tt,0);oof[held]=v;tests.append(t);np.savez(path,valid=v,test=t)
    del net,opt,scaler,sch;gc.collect();torch.cuda.empty_cache()
np.savez(root/'e5-probs.npz',train=oof,test=np.mean(tests,0))
print('E5 grouped OOF',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)

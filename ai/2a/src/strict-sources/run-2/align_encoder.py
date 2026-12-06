"""Cross-encode each claim with its post and supervise evidence for the edited span."""
from pathlib import Path
from difflib import SequenceMatcher
import gc,re
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from transformers import AutoTokenizer
from augment import augment
from transfer_edits import spans
import finetune as ft

root=Path(__file__).resolve().parent
tr,te=[pd.read_csv(root/'data'/f'{s}.csv',dtype=str) for s in ('train','test')]
classes=np.array(['supported','contradicted','not_stated'])
n=len(tr);total=n+len(te)
y=pd.Categorical(tr.label,categories=classes).codes.astype(int)
tok=AutoTokenizer.from_pretrained(ft.src,local_files_only=True,use_fast=True)
dev='cuda' if torch.cuda.is_available() else 'cpu'
def rawrows(frame):
    rows={}
    for source,g in frame.groupby('text',sort=False):
        claims={i:ft.norm(c) for i,c in g.claim.items()}
        pieces={i:spans(c) for i,c in claims.items()}
        words={i:[v[0] for v in seq] for i,seq in pieces.items()}
        for i,c in claims.items():
            nearest=max((j for j in claims if i!=j),key=lambda j:SequenceMatcher(None,words[i],words[j],autojunk=False).ratio(),default=None)
            marks=[]
            if nearest is not None:
                matcher=SequenceMatcher(None,words[i],words[nearest],autojunk=False)
                if matcher.ratio()>.45:
                    for op,a,b,_,_ in matcher.get_opcodes():
                        if op!='equal' and a<b:marks.append((pieces[i][a][1],pieces[i][b-1][2]))
            rows[i]=(ft.norm(ft.context(source,c)),c,marks)
    return [rows[i] for i in frame.index]
def encode(frame):
    rows=rawrows(frame);out=[]
    for start in range(0,len(rows),128):
        batch=rows[start:start+128]
        pack=tok([r[0] for r in batch],[r[1] for r in batch],return_offsets_mapping=True,truncation=True,max_length=242)
        for j,(_,_,marks) in enumerate(batch):
            sides=pack.sequence_ids(j);off=pack['offset_mapping'][j]
            post=[t==0 for t in sides];claim=[t==1 for t in sides]
            changed=[t==1 and any(a<right and b>left for left,right in marks) for t,(a,b) in zip(sides,off)]
            out.append(({k:pack[k][j] for k in ('input_ids','attention_mask','token_type_ids')},post,claim,changed))
    return out
original=pd.concat([tr,te],ignore_index=True)
base=encode(original)
def collate(batch):
    data,ix=zip(*batch)
    inp=tok.pad([r[0] for r in data],return_tensors='pt',pad_to_multiple_of=8).to(dev)
    length=inp.input_ids.size(1)
    masks=[torch.tensor([list(r[pos])+[False]*(length-len(r[pos])) for r in data],device=dev) for pos in [1,2,3]]
    return inp,*masks,np.asarray(ix)
class Align(nn.Module):
    def __init__(self):
        super().__init__();self.base=ft.init_model()
        self.project=nn.Linear(768,96,bias=False)
        self.local=nn.Sequential(nn.Linear(96*4+1,96),nn.GELU(),nn.LayerNorm(96))
        self.token_head=nn.Linear(96,1)
        self.correction=nn.Sequential(nn.LayerNorm(96*4+2),nn.Linear(96*4+2,96),nn.GELU(),nn.Dropout(.12),nn.Linear(96,3))
        nn.init.zeros_(self.correction[-1].weight);nn.init.zeros_(self.correction[-1].bias)
    def forward(self,inputs,source,claim,changed):
        enc=self.base.bert(**inputs)
        token=self.project(enc.last_hidden_state)
        unit=nn.functional.normalize(token.float(),dim=-1)
        sim=torch.bmm(unit,unit.transpose(1,2)).masked_fill(~source[:,None,:],-100.)
        attn=(sim*10).softmax(-1).to(token.dtype)
        aligned=torch.bmm(attn,token)
        local=self.local(torch.cat([token,aligned,token-aligned,token*aligned,sim.amax(2,keepdim=True).to(token.dtype)],dim=-1))
        def pool(mask):
            mean=(local*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
            mx=local.masked_fill(~mask[:,:,None],-1000.).amax(1)
            return mean,torch.where(mask.any(1,keepdim=True),mx,torch.zeros_like(mx))
        mean,maxc=pool(claim);detail,maxd=pool(changed)
        feats=torch.cat([mean,maxc,detail,maxd,changed.sum(1,keepdim=True)/20,claim.sum(1,keepdim=True)/80],dim=-1)
        # The published NLI head may use a different convention; use config labels when explicit.
        raw=self.base.classifier(self.base.dropout(enc.pooler_output))
        names={str(v).lower():int(k) for k,v in self.base.config.id2label.items()}
        mapping=[names.get('entailment',0),names.get('contradiction',1),names.get('neutral',2)]
        final=raw[:,mapping]+self.correction(feats)
        mark_score=(self.token_head(local).squeeze(-1)*changed).sum(1)/changed.sum(1).clamp_min(1)
        return final,mark_score
def predict(model,indices):
    model.eval();out=[]
    with torch.inference_mode():
        for inp,p,c,h,ix in DataLoader([(base[i],i) for i in indices],batch_size=24,collate_fn=collate):
            with torch.autocast(dev,enabled=dev=='cuda'):v,_=model(inp,p,c,h)
            out.append(v.float().softmax(1).cpu().numpy())
    return np.concatenate(out)
folds=StratifiedGroupKFold(3,shuffle=True,random_state=42)
oof=np.zeros((n,3));tests=[]
for fold,(fit,held) in enumerate(folds.split(tr,y,tr.text)):
    ft.seed(502+fold);path=root/f'align-fold-{fold}.npz'
    if path.exists():
        d=np.load(path);oof[held]=d['valid'];tests.append(d['test']);continue
    synth=augment(tr.iloc[fit]).reset_index(drop=True)
    enc=encode(synth)
    labels=np.r_[y,np.full(len(te),-1),pd.Categorical(synth.label,categories=classes).codes]
    training=[(base[i],i) for i in fit]+[(item,total+k) for k,item in enumerate(enc)]
    loader=DataLoader(training,batch_size=16,shuffle=True,collate_fn=collate)
    net=Align().to(dev)
    opt=torch.optim.AdamW([{'params':net.base.parameters(),'lr':1.6e-5},{'params':[p for k,p in net.named_parameters() if not k.startswith('base.')],'lr':9e-5}],weight_decay=.01)
    steps=len(loader)*5
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:min((i+1)/max(1,.07*steps),max(.1,(steps-i)/(.93*steps))))
    scaler=torch.amp.GradScaler('cuda',enabled=dev=='cuda')
    vv=[];tt=[]
    for epoch in range(5):
        net.train()
        for inp,p,c,h,ix in loader:
            opt.zero_grad(set_to_none=True)
            t=torch.tensor(labels[ix],device=dev)
            with torch.autocast(dev,enabled=dev=='cuda'):
                z,detail=net(inp,p,c,h)
                real=(t!=2)&h.any(1)
                aux=nn.functional.binary_cross_entropy_with_logits(detail,(t==0).float(),reduction='none')
                loss=nn.functional.cross_entropy(z,t,label_smoothing=.015)+.18*(aux*real).sum()/real.sum().clamp_min(1)
            scaler.scale(loss).backward();scaler.unscale_(opt);nn.utils.clip_grad_norm_(net.parameters(),1)
            scale=scaler.get_scale();scaler.step(opt);scaler.update()
            if scaler.get_scale()>=scale:sched.step()
        v=predict(net,held)
        print('alignment fold',fold,'epoch',epoch+1,'F1',f1_score(y[held],v.argmax(1),average='macro'),flush=True)
        if epoch>=3:vv.append(v);tt.append(predict(net,np.arange(n,total)))
        if epoch>=3:
            from capture_extra import save_development_checkpoint
            save_development_checkpoint(net,f'align-fold-{fold}-epoch-{epoch+1}','/kaggle/working/extra-trained')
    v=np.mean(vv,axis=0);t=np.mean(tt,axis=0);oof[held]=v;tests.append(t)
    np.savez(path,valid=v,test=t)
    del net,opt,sched,scaler;gc.collect();torch.cuda.empty_cache()
np.savez(root/'align-probs.npz',train=oof,test=np.mean(tests,0))
print('aligned OOF',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)

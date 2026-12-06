"""Learn to locate the disputed detail in the source, then score its agreement with each alternative."""
from difflib import SequenceMatcher
from pathlib import Path
import gc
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
train,test=[pd.read_csv(root/'data'/f'{p}.csv') for p in ('train','test')]
classes=['supported','contradicted','not_stated']
y=pd.Categorical(train.label,categories=classes).codes.astype(int)
tok=AutoTokenizer.from_pretrained(ft.src,local_files_only=True)
device='cuda' if torch.cuda.is_available() else 'cpu'
def make_examples(frame,labels=None):
    examples={}
    for source,g in frame.groupby('text',sort=False):
        pieces={i:spans(s) for i,s in g.claim.items()}
        tokens={i:[a[0] for a in row] for i,row in pieces.items()}
        for i,claim in g.claim.items():
            label=labels[i] if labels is not None else -1
            a=tokens[i]
            j=max((j for j in g.index if j!=i),key=lambda j:SequenceMatcher(None,a,tokens[j],autojunk=False).ratio(),default=None)
            text=claim;own=[];other=[];best_peer=None
            if j is not None:
                b=tokens[j];m=SequenceMatcher(None,a,b,autojunk=False)
                if m.ratio()>.50:
                    best_peer=j
                    for op,l,h,k,z in reversed(m.get_opcodes()):
                        if op=='equal':continue
                        if h>l:
                            own.insert(0,claim[pieces[i][l][1]:pieces[i][h-1][2]])
                            left,right=pieces[i][l][1],pieces[i][h-1][2]
                        else:left=right=pieces[i][l][1] if l<len(a) else len(claim)
                        text=text[:left]+' [MASK] '+text[right:]
                        if z>k:other.insert(0,g.claim[j][pieces[j][k][1]:pieces[j][z-1][2]])
            own=' / '.join(own);other=' / '.join(other)
            # Visibility of a phrase in the post is an input feature. Selecting the true alternative is auxiliary supervision only in training.
            premise=ft.norm(ft.context(source,claim+' '+other))
            query=ft.norm(text)+' [SEP] '+ft.norm(own)+' [SEP] '+ft.norm(other) if own or other else ft.norm(claim)
            enc=tok(query,premise,return_offsets_mapping=True,truncation=True,max_length=272)
            offsets=enc.pop('offset_mapping');seq=enc.sequence_ids();inp=enc['input_ids']
            source_mask=np.array([v==1 for v in seq])
            seps=[k for k,(v,side) in enumerate(zip(inp,seq)) if side==0 and v==tok.sep_token_id]
            own_mask=np.zeros(len(seq),bool);alt_mask=own_mask.copy()
            if len(seps)>=2:
                own_mask[seps[-2]+1:seps[-1]]=True
                alt_mask[seps[-1]+1:]=np.array([v==0 for v in seq[seps[-1]+1:]])
            gold=own if label==0 else (other if label==1 and best_peer is not None and labels[best_peer]==0 else '')
            matches=np.zeros(len(seq),bool)
            for phrase in gold.split(' / '):
                if len(phrase)<2:continue
                starts=[];lo=0
                while True:
                    pos=premise.lower().find(phrase.lower(),lo)
                    if pos<0:break
                    starts.append(pos);lo=pos+len(phrase)
                if len(starts)!=1:continue
                lo=starts[0];hi=lo+len(phrase)
                matches|=source_mask&np.array([l<hi and h>lo for l,h in offsets])
            examples[i]=(dict(enc),source_mask,own_mask,alt_mask,matches)
    return [examples[i] for i in frame.index]
def collate(rows):
    ex,lab=zip(*rows)
    data=tok.pad([z[0] for z in ex],return_tensors='pt',pad_to_multiple_of=8).to(device)
    L=data.input_ids.size(1)
    masks=[torch.as_tensor(np.stack([np.pad(z[k],(0,L-len(z[k]))) for z in ex]),device=device) for k in range(1,5)]
    return data,*masks,torch.tensor(lab,device=device)
class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.nli=ft.init_model()
        self.project=nn.Linear(768,128)
        self.answer=nn.Linear(768,1)
        self.head=nn.Sequential(nn.Linear(128*5+4,192),nn.LayerNorm(192),nn.GELU(),nn.Dropout(.12),nn.Linear(192,3))
    def forward(self,enc,source,own,alt):
        h=self.nli.bert(**enc)
        hidden=h.last_hidden_state
        spanscore=self.answer(hidden).squeeze(-1).float().masked_fill(~source,-100.)
        pr=spanscore.softmax(1);z=self.project(hidden)
        rep=(pr[:,:,None]*z).sum(1)
        def pool(mask):return (mask[:,:,None]*z).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        a=pool(own);b=pool(alt)
        cues=torch.stack([own.sum(1)/16,alt.sum(1)/16,pr.max(1).values,-(pr*pr.clamp_min(1e-8).log()).sum(1)/5],axis=1)
        out=self.head(torch.cat([rep,a,b,rep*a,rep*b,cues],axis=1))
        return self.nli.classifier(self.nli.dropout(h.pooler_output))+out,spanscore
def predict(net,rows):
    net.eval();out=[]
    with torch.inference_mode():
        for enc,s,a,b,_,_ in DataLoader([(z,0) for z in rows],collate_fn=collate,batch_size=20):
            with torch.autocast(device,enabled=device=='cuda'):scores=net(enc,s,a,b)[0]
            out.append(scores.float().softmax(1).cpu().numpy())
    return np.concatenate(out)
real=make_examples(train,y);test_rows=make_examples(test)
oof=np.zeros((len(train),3));tests=[]
for fold,(fit,held) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(train,y,train.text)):
    ft.seed(1642+fold);path=root/f'slot-fold-{fold}.npz'
    if path.exists():
        z=np.load(path);oof[held]=z['valid'];tests.append(z['test']);continue
    synth=augment(train.iloc[fit]).reset_index(drop=True);slab=pd.Categorical(synth.label,categories=classes).codes.astype(int)
    synthetic=make_examples(synth,slab)
    data=[(real[i],int(y[i])) for i in fit]+list(zip(synthetic,slab))
    loader=DataLoader(data,batch_size=12,collate_fn=collate,shuffle=True)
    net=Reader().to(device);opt=torch.optim.AdamW([{'params':net.nli.parameters(),'lr':1.6e-5},{'params':[v for k,v in net.named_parameters() if not k.startswith('nli.')],'lr':7e-5}],weight_decay=.01)
    steps=5*len(loader);sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda k:min((k+1)/max(1,.07*steps),max(.10,(steps-k)/(.93*steps))))
    scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda');vv=[];tt=[]
    for epoch in range(5):
        net.train()
        for enc,s,a,b,target,lab in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device,enabled=device=='cuda'):
                logits,raw=net(enc,s,a,b)
                matched=target.any(1)
                extract=-((raw.log_softmax(1)*target).sum(1)/target.sum(1).clamp_min(1))
                loss=nn.functional.cross_entropy(logits,lab,label_smoothing=.02)+.23*(extract*matched).sum()/matched.sum().clamp_min(1)
            scaler.scale(loss).backward();scaler.unscale_(opt);nn.utils.clip_grad_norm_(net.parameters(),1)
            scale=scaler.get_scale();scaler.step(opt);scaler.update()
            if scaler.get_scale()>=scale:sched.step()
        v=predict(net,[real[i] for i in held])
        print('slot',fold,'epoch',epoch+1,'F1',f1_score(y[held],v.argmax(1),average='macro'),flush=True)
        if epoch>=3:vv.append(v);tt.append(predict(net,test_rows))
    v=np.mean(vv,0);t=np.mean(tt,0);oof[held]=v;tests.append(t);np.savez(path,valid=v,test=t)
    del net,opt,sched,scaler;gc.collect();torch.cuda.empty_cache()
np.savez(root/'slot-probs.npz',train=oof,test=np.mean(tests,0))
print('slot grouped OOF',100*f1_score(y,oof.argmax(1),average='macro'),flush=True)

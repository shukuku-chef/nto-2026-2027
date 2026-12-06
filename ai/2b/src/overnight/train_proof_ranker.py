"""Train a small cross-encoder to rank candidate answers and their dated sources."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

from compare import read, score

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('fold',type=int,choices=range(5))
parser.add_argument('--epochs',type=int,default=2)
parser.add_argument('--steps',type=int,default=0)
args=parser.parse_args()
train,test=[read(root/'data'/f'{s}.csv') for s in ('train','test')]
q=pd.concat([train,test])
gold=score.load_gold([str(root/'data/train.csv')])
groups=read(root/'data/train_groups.csv').loc[train.index,'group']
n=len(train)
splits=[*GroupKFold(4).split(train,groups=groups),(np.arange(n),np.arange(n,len(q)))]
fit,held=splits[args.fold]
if args.fold<4:
    assert not set(groups.iloc[fit]).intersection(groups.iloc[held])
with gzip.open(root/'checks/joint-proof-inputs.jsonl.gz','rt',encoding='utf-8') as f:
    rows=[json.loads(line) for line in f]
owners=np.array([v[0] for v in rows])
selections=[np.flatnonzero(owners==i) for i in range(len(q))]
assert all(len(s)>0 for s in selections)
scores=np.zeros(len(rows),dtype='float32')
correct=np.zeros_like(scores)
ground=np.zeros_like(scores)
for j,(i,answer,evidence,*_) in enumerate(rows):
    if i>=n:
        break
    outcome=score.score_item(gold[i],{'answer':answer,'evidence':evidence.split()})
    scores[j]=outcome['s']
    correct[j]=float(outcome['a']>0)
    ground[j]=float(outcome['grounded'])
shape=torch.tensor([v[-1] for v in rows],dtype=torch.float32)
used=np.flatnonzero(np.isin(owners,fit))
shape=(shape-shape[used].mean(0))/shape[used].std(0).clamp(min=.1)
device='cuda'
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.74)
seed=932+args.fold
rng=np.random.default_rng(seed)
torch.manual_seed(seed)
encoder=root.parent/'e5-fp16'
tok=AutoTokenizer.from_pretrained(encoder,local_files_only=True)
base=AutoModel.from_pretrained(encoder,dtype=torch.float32,local_files_only=True).cuda()
for p in base.parameters():
    p.requires_grad=False
for layer in base.encoder.layer[-4:]:
    for p in layer.parameters():
        p.requires_grad=True
head=nn.Sequential(nn.LayerNorm(base.config.hidden_size+shape.shape[1]),
                   nn.Linear(base.config.hidden_size+shape.shape[1],96),
                   nn.GELU(),nn.Dropout(.10),nn.Linear(96,3)).cuda()
optimizer=torch.optim.AdamW([
    {'params':[p for p in base.parameters() if p.requires_grad],'lr':2e-5},
    {'params':head.parameters(),'lr':1.2e-3},
],weight_decay=.015)
amp=torch.amp.GradScaler('cuda')

def logits(idx):
    inputs=tok([rows[j][3] for j in idx],[rows[j][4] for j in idx],
               padding=True,truncation=True,max_length=208,return_tensors='pt').to(device)
    states=base(**inputs).last_hidden_state
    mask=inputs.attention_mask[:,:,None]
    pool=(states*mask).sum(1)/mask.sum(1)
    return head(torch.cat([pool,shape[idx].to(device)],dim=1)).float()

def pair_choices(i):
    idx=selections[i]
    y=scores[idx]
    pairs=np.argwhere(y[:,None]-y[None,:]>.04)
    if not len(pairs):return None
    gap=y[pairs[:,0]]-y[pairs[:,1]]
    # Let the model see near misses as well as very poor answers.
    w=.35+gap
    if rng.random()<.6:
        w *= np.where((pairs[:,0]==0)|(pairs[:,1]==0),2.,1.)
    a,b=pairs[int(rng.choice(len(pairs),p=w/w.sum()))]
    return int(idx[a]),int(idx[b]),float(gap[np.flatnonzero((pairs[:,0]==a)&(pairs[:,1]==b))[0]])

for epoch in range(args.epochs):
    base.train()
    head.train()
    pairs=[p for i in rng.permutation(fit) if (p:=pair_choices(i)) is not None]
    if args.steps:
        pairs=pairs[:args.steps]
    losses=[]
    for j in range(0,len(pairs),8):
        batch=pairs[j:j+8]
        idx=np.array([(a,b) for a,b,_ in batch]).reshape(-1)
        severity=np.array([np.sqrt(gold[owners[a]]['_w'])*gap for a,_,gap in batch],dtype='float32')
        weight=torch.tensor(severity,device=device)
        hit=torch.tensor(correct[idx],device=device)
        cited=torch.tensor(ground[idx],device=device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device,dtype=torch.float16):
            p=logits(idx)
            ranking=torch.nn.functional.softplus(p[1::2,0]-p[::2,0])
            binary=torch.nn.functional.binary_cross_entropy_with_logits
            loss=(weight*ranking).sum()/weight.sum()+.35*binary(p[:,1],hit)+.2*binary(p[:,2],cited)
        amp.scale(loss).backward()
        amp.unscale_(optimizer)
        nn.utils.clip_grad_norm_([p for g in optimizer.param_groups for p in g['params']],1.)
        amp.step(optimizer)
        amp.update()
        losses.append(float(loss.detach()))
        if j%128==0 or j+len(batch)==len(pairs):
            print('Fold',args.fold,'epoch',epoch+1,'pairs',j+len(batch),'/',len(pairs),
                  'loss',round(float(np.mean(losses[-16:])),3),
                  'peak MiB',round(torch.cuda.max_memory_reserved()/2**20),flush=True)

base.eval()
head.eval()
all_held=np.concatenate([selections[i] for i in held])
raw=np.zeros((len(rows),3),dtype='float32')
with torch.inference_mode(),torch.autocast(device,dtype=torch.float16):
    for j in range(0,len(all_held),24):
        idx=all_held[j:j+24]
        raw[idx]=logits(idx).cpu().numpy()
pred=[]
modified=0
for i in held:
    idx=selections[i]
    t=raw[idx]
    value=.65*t[:,0]+.25*t[:,1]+.10*t[:,2]
    selected=int(np.argmax(value))
    selected=selected if value[selected]-value[0]>.25 else 0
    modified+=selected!=0
    _,a,ev,*_=rows[idx[selected]]
    pred.append((q.index[i],a,ev))
out=pd.DataFrame(pred,columns=['qid','answer','evidence']).set_index('qid')
base_path=root/'checks'/f'trained-proof-{args.fold}-base.csv'
target=root/'checks'/f'trained-proof-{args.fold}.csv'
pd.DataFrame([(q.index[i],rows[selections[i][0]][1],rows[selections[i][0]][2]) for i in held],
             columns=['qid','answer','evidence']).to_csv(base_path,index=False)
out.to_csv(target)
print('Changed',modified,'of',len(held),flush=True)
if args.fold<4:
    for p in (base_path,target):
        print(p.name,score.run(str(p),[str(root/'data/train.csv')],subset=True)[1]['S'],flush=True)

"""Score arithmetic explanations with a small E5 cross-encoder."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from sklearn.model_selection import GroupKFold
from transformers import AutoModel,AutoTokenizer
from compare import read,compare

here=Path(__file__).resolve().parent
data=here/'data'
base=here.parent
sys.path.insert(0,str(data))
import score
train,test=[read(data/f'{s}.csv') for s in ('train','test')]
q=pd.concat([train,test])
groups=read(data/'train_groups.csv').loc[train.index,'group']
tok=AutoTokenizer.from_pretrained(base/'e5-fp16',local_files_only=True)
records={}
for row in json.loads((here/'proof-pairs.json').read_text()):
    k=row['qid']
    r=q.loc[k]
    inp=tok([r.question+' Единица: '+r.unit]*len(row['keys']),row['texts'],
            truncation='only_second',max_length=176)
    entries=[{key:vals[j] for key,vals in inp.items()} for j in range(len(row['keys']))]
    if k in train.index:
        target=score.norm(r.answer,r.answer_format)[0]
        labels=np.array([score.correct(score.norm(a,r.answer_format)[0],target,r.answer_format) for a in row['keys']])
    else:labels=np.zeros(len(entries),dtype=bool)
    pri=np.array(row['scores'],dtype='f')
    records[k,row['view']]=(row['keys'],entries,labels,pri-pri.max())
class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=AutoModel.from_pretrained(base/'e5-fp16',dtype=torch.float32,local_files_only=True).cuda()
        self.base.requires_grad_(False)
        for layer in self.base.encoder.layer[-4:]:layer.requires_grad_(True)
        d=self.base.config.hidden_size
        self.head=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,1)).cuda()
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
    def forward(self,batch):
        h=self.base(**batch).last_hidden_state
        mask=batch.attention_mask[:,:,None]
        return self.head((h*mask).sum(1)/mask.sum(1)).flatten()
def evaluate(model,held):
    out={}
    model.eval()
    with torch.inference_mode():
        for i in held:
            key=q.index[i]
            if (key,0) not in records:continue
            opts,entries,labels,pri=records[key,0]
            batch=tok.pad(entries,return_tensors='pt').to('cuda')
            with torch.autocast('cuda',dtype=torch.float16):logits=model(batch)
            out[key]=logits.float().cpu().numpy()
    return out
def fit_fold(fit,held,k):
    path=here/f'proof-fold-{k}.json'
    if path.exists():return json.loads(path.read_text())
    model=Reader()
    optimizer=torch.optim.AdamW([{'params':[p for p in model.base.parameters() if p.requires_grad],'lr':2e-5},
                                  {'params':model.head.parameters(),'lr':9e-4}],weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda')
    rng=np.random.default_rng(42+k)
    available=[(q.index[i],view) for i in fit for view in (0,1) if (q.index[i],view) in records and records[q.index[i],view][2].any()]
    held_preds=[]
    for epoch in range(3):
        model.train()
        order=rng.permutation(len(available))
        for start in range(0,len(order),3):
            items=[]
            for n in order[start:start+3]:
                opts,entries,labels,pri=records[available[n]]
                pos=rng.choice(np.flatnonzero(labels))
                neg=np.flatnonzero(~labels)
                if not len(neg):continue
                take=np.r_[pos,neg[:2],rng.choice(neg[2:],min(3,len(neg[2:])),replace=False)]
                items.append(([entries[j] for j in take],pri[take]))
            if not items:continue
            inp=tok.pad([x for entries,_ in items for x in entries],return_tensors='pt').to('cuda')
            with torch.autocast('cuda',dtype=torch.float16): logits=model(inp).float()
            split=torch.split(logits,[len(v) for _,v in items])
            losses=[]
            for logit,(_,p) in zip(split,items):
                logit=logit+torch.as_tensor(p,device='cuda')*.65
                losses.append(-F.log_softmax(logit,dim=0)[0])
            loss=torch.stack(losses).mean()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(),1)
            scaler.step(optimizer)
            scaler.update()
        if epoch>=1:
            held_preds.append(evaluate(model,held))
            if k==4:
                params={n:p.detach().half().cpu().contiguous() for n,p in model.named_parameters() if p.requires_grad}
                save_file(params,str(here/f'proof-epoch-{epoch+1}.safetensors'))
    output={qid:np.mean([p[qid] for p in held_preds],axis=0).tolist() for qid in held_preds[0]}
    path.write_text(json.dumps(output))
    return output
pred=pd.concat([read(here/('grounded'+s+'.csv')) for s in ('-oof','')]).loc[q.index]
if '--fit-final' in sys.argv:
    torch.manual_seed(46)
    logits=fit_fold(np.arange(len(train)),np.arange(len(train),len(q)),4)
    for qid,l in logits.items():
        opts,_,_,pri=records[qid,0]
        pred.at[qid,'answer']=opts[np.argmax(.65*pri+np.array(l))]
    pred.loc[test.index].to_csv(here/'proof-reader.csv')
    raise SystemExit(0)

if '--inference' in sys.argv:
    from safetensors.torch import load_file
    model=Reader()
    held=np.arange(len(train),len(q))
    predictions=[]
    for epoch in (2,3):
        model.load_state_dict(load_file(str(here/f'proof-epoch-{epoch}.safetensors')),strict=False)
        predictions.append(evaluate(model,held))
    for key in predictions[0]:
        opts,_,_,prior=records[key,0]
        avg=.5*(predictions[0][key]+predictions[1][key])
        pred.at[key,'answer']=opts[np.argmax(.65*prior+avg)]
    pred.loc[test.index].to_csv(here/'proof-reader.csv')
    raise SystemExit(0)

folds=list(GroupKFold(4).split(train,groups=groups))
folds.append((np.arange(len(train)),np.arange(len(train),len(q))))
for k,(fit,held) in enumerate(folds):
    torch.manual_seed(42+k)
    logits=fit_fold(fit,held,k)
    for qid,l in logits.items():
        opts,_,_,pri=records[qid,0]
        pred.at[qid,'answer']=opts[np.argmax(.65*pri+np.array(l))]
    print('fold',k,flush=True)
for part,s in [(train,'-oof'),(test,'')]:
    pred.loc[part.index].to_csv(here/('proof-reader'+s+'.csv'))
compare(here/'grounded-oof.csv',here/'proof-reader-oof.csv')

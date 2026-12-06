"""Learn a small cross-encoder on official evidence and grouped hard negatives."""
from pathlib import Path
import re,random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer,AutoModel
from sklearn.model_selection import GroupKFold
from scipy.special import logit
root=Path(__file__).resolve().parent
data=root/'data'
tr,te=[pd.read_csv(data/f'{p}.csv',dtype=str,keep_default_na=False) for p in ('train','test')]
qs=pd.concat([tr,te],ignore_index=True)
groups=tr.merge(pd.read_csv(data/'train_groups.csv'),on='qid')['group']
cor=pd.read_parquet(data/'corpus.parquet')
texts=cor.text.fillna('').to_numpy();dates=cor.date.astype(str).to_numpy()
ids=cor.post_id.to_numpy()
lookup={int(j):i for i,j in enumerate(ids)}
obj=np.load(root/'retrieval-candidates.npz')
idx=obj['idx'];prior=obj['ranking']
train_gold=[{lookup[int(x)] for x in r.evidence.split() if dates[lookup[int(x)]]<=r.asked_at} for r in tr.itertuples()]
weights=root/'e5-fp16'
tok=AutoTokenizer.from_pretrained(weights,local_files_only=True)
dev='cuda' if torch.cuda.is_available() else 'cpu'
class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.base=AutoModel.from_pretrained(weights,local_files_only=True).float()
        self.base.requires_grad_(False)
        for layer in self.base.encoder.layer[-3:]:layer.requires_grad_(True)
        self.head=nn.Linear(self.base.config.hidden_size,1)
    def forward(self,b):
        h=self.base(**b).last_hidden_state
        return self.head((h*b.attention_mask[:,:,None]).sum(1)/b.attention_mask.sum(1,keepdim=True)).flatten()
def collate(rows):
    qi,di,labels=zip(*rows)
    q=[qs.question.iloc[i] for i in qi]
    docs=[texts[j] for j in di]
    batch=tok(q,docs,truncation='only_second',padding=True,max_length=192,return_tensors='pt')
    return batch.to(dev),torch.tensor(labels,dtype=torch.float32,device=dev)
def fit_predict(train,valid,fold):
    path=root/f'cross-fold-{fold}.npz'
    if path.exists():return np.load(path)['scores']
    seed=42+fold
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    rng=np.random.default_rng(seed)
    net=Ranker().to(dev)
    opt=torch.optim.AdamW([{'params':net.base.parameters(),'lr':1.8e-5},{'params':net.head.parameters(),'lr':4e-4}],weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',enabled=dev=='cuda')
    for epoch in range(2):
        rows=[]
        for i in train:
            pos=sorted(train_gold[i])
            if len(pos)>5:pos=rng.choice(pos,5,replace=False)
            neg=[j for j in idx[i] if j not in train_gold[i]]
            if len(pos)==0:continue
            negatives=list(neg[:3])+list(rng.choice(neg[3:],min(len(neg)-3,5),replace=False))
            rows.extend((i,j,1) for j in pos)
            rows.extend((i,j,0) for j in negatives)
        net.train()
        for batch,y in DataLoader(rows,batch_size=24,shuffle=True,collate_fn=collate):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev,enabled=dev=='cuda'):
                pred=net(batch)
                loss=nn.functional.binary_cross_entropy_with_logits(pred,y)
            scaler.scale(loss).backward();scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(),1)
            scaler.step(opt);scaler.update()
    if fold==4:
        from safetensors.torch import save_file
        tuned={name:value.detach().cpu().half().contiguous() for name,value in net.named_parameters() if value.requires_grad}
        save_file(tuned,str(root/'cross-tuned.safetensors'))
    net.eval()
    samples=[(i,j,0) for i in valid for j in idx[i]]
    preds=[]
    with torch.inference_mode():
        for batch,_ in DataLoader(samples,batch_size=48,collate_fn=collate):
            with torch.autocast(dev,enabled=dev=='cuda'):p=net(batch)
            preds.extend(p.float().cpu().numpy())
    scores=np.asarray(preds).reshape(len(valid),-1)
    np.savez(path,scores=scores)
    print('cross fold',fold,'complete',flush=True)
    return scores
if __name__=='__main__' and '--inference' in __import__('sys').argv:
    from safetensors.torch import load_file
    model=Ranker().to(dev)
    model.load_state_dict(load_file(str(root/'cross-tuned.safetensors')),strict=False)
    model.eval()
    held=np.arange(len(tr),len(qs))
    pairs=[(i,j,0) for i in held for j in idx[i]]
    logits=[]
    with torch.inference_mode():
        for batch,_ in DataLoader(pairs,batch_size=48,collate_fn=collate):
            with torch.autocast(dev,enabled=dev=='cuda'): v=model(batch)
            logits.extend(v.float().cpu().numpy())
    raw=np.array(logits).reshape(len(held),-1)
    combined=logit(np.clip(prior[held],1e-5,1-1e-5))+raw
    ranked=np.take_along_axis(idx[held],np.argsort(-combined,axis=1),axis=1)
    prediction=pd.read_csv(root/'hybrid.csv',dtype=str,keep_default_na=False).set_index('qid').loc[te.qid]
    prediction['evidence']=[' '.join(map(str,ids[j[:5]])) for j in ranked]
    prediction.to_csv(root/'cross.csv')
    raise SystemExit(0)

all_scores=np.zeros_like(prior)
for fold,(train,valid) in enumerate(GroupKFold(4).split(tr,groups=groups)):
    all_scores[valid]=fit_predict(train,valid,fold)
va=np.arange(len(tr),len(qs))
all_scores[va]=fit_predict(np.arange(len(tr)),va,4)
def ap(order,g):
    hits=np.array([j in g for j in order[:5]])
    return np.sum(hits*np.cumsum(hits)/np.arange(1,6))/max(1,min(5,len(g)))
factors=[0,.25,.5,1,2,4]
results=[]
for a in factors:
    combined=logit(np.clip(prior,1e-5,1-1e-5))+a*all_scores
    ranked=np.take_along_axis(idx,np.argsort(-combined,axis=1),axis=1)
    values=np.array([ap(ranked[i],g) for i,g in enumerate(train_gold)])
    group_size=tr.groupby('question').qid.transform('size').to_numpy()
    weights=tr.level.map({'light':1,'medium':2,'heavy':4}).to_numpy()/group_size
    results.append(np.average(values,weights=weights))
print('Weighted evidence AP@5',dict(zip(factors,results)),flush=True)
combined=logit(np.clip(prior,1e-5,1-1e-5))+factors[np.argmax(results)]*all_scores
ranked=np.take_along_axis(idx,np.argsort(-combined,axis=1),axis=1)
for part,index in [('train',np.arange(len(tr))),('test',va)]:
    suffix='-oof.csv' if part=='train' else '.csv'
    old=pd.read_csv(root/('hybrid'+suffix),dtype=str,keep_default_na=False).set_index('qid').loc[qs.qid.iloc[index]].reset_index()
    old['evidence']=[' '.join(map(str,ids[j[:5]])) for j in ranked[index]]
    old.to_csv(root/('cross'+suffix),index=False)

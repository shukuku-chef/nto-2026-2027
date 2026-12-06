"""Predict the joint labels of two claims in the same post, including reversed order."""
from pathlib import Path
from difflib import SequenceMatcher
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
import finetune as ft
from transformers import AutoTokenizer
root=Path(__file__).resolve().parent
train,test=[pd.read_csv(root/'data'/f'{n}.csv',dtype=str) for n in ('train','test')]
df=pd.concat([train,test],ignore_index=True)
classes=['contradicted','not_stated','supported']
y=np.array([classes.index(v) for v in train.label])
def edges(frame):
    result=[]
    for _,g in frame.groupby('text',sort=False):
        u={i:s.lower().split() for i,s in g.claim.items()}
        links=[]
        for i in u:
            for j in u:
                if i<j:links.append((SequenceMatcher(None,u[i],u[j],autojunk=False).ratio(),i,j))
        parent={i:i for i in u}
        def find(i):
            while parent[i]!=i:i=parent[i]
            return i
        for _,i,j in sorted(links,reverse=True):
            a,b=find(i),find(j)
            if a!=b:parent[a]=b;result.append((i,j))
    return np.asarray(result,dtype=int)
ed=edges(df);n=len(train)
ft.pack()
tok=AutoTokenizer.from_pretrained(ft.src,local_files_only=True)
first=[];second=[]
def add_pairs(frame,pairs):
    for i,j in pairs:
        for a,b in [(i,j),(j,i)]:
            p=frame.loc[a,'text'];left=frame.loc[a,'claim'];right=frame.loc[b,'claim']
            first.append(ft.norm(ft.context(p,left+' '+right)))
            second.append('А: '+ft.norm(left)+' [SEP] Б: '+ft.norm(right))
add_pairs(df,ed)
# Counterfactual posts come exclusively from the training side of each split.
from augment import augment
synthetic=augment(train).reset_index(drop=True)
s_edges=edges(synthetic);add_pairs(synthetic,s_edges)
tokens=tok(first,second,max_length=256,truncation=True)
target=[]
for edge,labels in [(ed,np.r_[y,np.zeros(len(test),dtype=int)]),(s_edges,np.array([classes.index(v) for v in synthetic.label]))]:
    for i,j in edge:target.extend([labels[i]*3+labels[j],labels[j]*3+labels[i]])
target=np.asarray(target)
def expanded(e):
    return np.stack((2*e,2*e+1),axis=1).ravel()
dev='cuda' if torch.cuda.is_available() else 'cpu'
def collate(indices):
    inputs=tok.pad([{k:tokens[k][i] for k in tokens} for i in indices],return_tensors='pt',pad_to_multiple_of=8)
    return inputs.to(dev),np.asarray(indices)
class Joint(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=ft.init_model().bert
        self.drop=nn.Dropout(.1);self.head=nn.Linear(768,9)
    def forward(self,inp):
        return self.head(self.drop(self.encoder(**inp).pooler_output))
def predict(model,idx):
    model.eval();out=[]
    with torch.inference_mode():
        for inp,_ in DataLoader(expanded(idx),batch_size=32,collate_fn=collate):
            with torch.autocast(dev,enabled=dev=='cuda'):p=model(inp)
            out.append(p.float().cpu().numpy())
    logits=np.concatenate(out).reshape(-1,2,3,3)
    return .5*(logits[:,0]+logits[:,1].transpose(0,2,1))
scores=np.zeros((len(ed),3,3))
test_rows=np.flatnonzero(ed[:,0]>=n);test_predictions=[]
for fold,(tr,va) in enumerate(StratifiedGroupKFold(3,shuffle=True,random_state=42).split(train,y,train.text)):
    ft.seed(42+fold);cache=root/f'pair-fold-{fold}.npz'
    val_rows=np.flatnonzero(np.isin(ed[:,0],va))
    if cache.exists():
        z=np.load(cache);scores[val_rows]=z['valid'];test_predictions.append(z['test']);continue
    model=Joint().to(dev)
    opt=torch.optim.AdamW([{'params':model.encoder.parameters(),'lr':1.8e-5},{'params':model.head.parameters(),'lr':1e-4}],weight_decay=.01)
    train_edges=np.flatnonzero(np.isin(ed[:,0],tr))
    aug_edges=np.flatnonzero(np.isin(synthetic.source.to_numpy()[s_edges[:,0]],tr))+len(ed)
    sel=expanded(np.r_[train_edges,aug_edges])
    loader=DataLoader(sel,batch_size=16,shuffle=True,collate_fn=collate)
    scaler=torch.amp.GradScaler('cuda',enabled=dev=='cuda')
    pred_valid=[];pred_test=[]
    for epoch in range(4):
        model.train()
        for inp,idx in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast(dev,enabled=dev=='cuda'):
                loss=nn.functional.cross_entropy(model(inp),torch.tensor(target[idx],device=dev))
            scaler.scale(loss).backward();scaler.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),1)
            scaler.step(opt);scaler.update()
        if epoch>=2:
            pred_valid.append(predict(model,val_rows));pred_test.append(predict(model,test_rows))
        print('pair fold',fold,'epoch',epoch+1,flush=True)
    scores[val_rows]=np.mean(pred_valid,axis=0)
    t=np.mean(pred_test,axis=0)
    test_predictions.append(t);np.savez(cache,valid=scores[val_rows],test=t)
    del model,opt,scaler;torch.cuda.empty_cache()
scores[test_rows]=np.mean(test_predictions,axis=0)
np.savez(root/'pair-scores.npz',edges=ed,logits=scores)
